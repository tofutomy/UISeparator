from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from uuid import uuid4

import httpx
from PIL import Image, ImageChops

from uisep.config import AppSettings
from uisep.core.image_ops import (
    bbox_iou,
    clamp_bounds,
    fuse_alpha_masks,
    grabcut_mask,
    mask_bounds,
    rectangular_mask,
)
from uisep.core.layering import infer_hierarchy, mark_mask_conflicts
from uisep.core.proposals import ComponentProposal, detect_ui_candidates, merge_proposals
from uisep.domain.models import Bounds, Confidence, LayerKind, ModelProfile
from uisep.domain.project import ProjectStore
from uisep.services.comfyui import ComfyUIBackend
from uisep.services.llama_runtime import LlamaRuntimeManager
from uisep.services.model_registry import MODEL_SPECS, ModelRegistry
from uisep.services.ocr import OCRReport, OCRService
from uisep.services.workflows import birefnet_workflow, qwen_layered_workflow, sam31_workflow

Progress = Callable[[str, float | None], None]


@dataclass(slots=True)
class AnalysisOptions:
    use_ocr: bool = True
    use_vlm: bool = True
    use_layered: bool = True
    use_sam: bool = True
    use_birefnet: bool = True
    max_components: int = 64
    sam_threshold: float = 0.5
    sam_refine_iterations: int = 2
    layered_resolution: int = 1024
    layered_layers: int = 8
    layered_steps: int = 50


@dataclass(slots=True)
class AnalysisResult:
    created_layer_ids: list[str] = field(default_factory=list)
    proposal_count: int = 0
    ocr_count: int = 0
    conflicts: int = 0
    warnings: list[str] = field(default_factory=list)
    used_models: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _LayeredProposal:
    rgba: Image.Image
    alpha: Image.Image
    bounds: Bounds


class AnalysisPipeline:
    def __init__(
        self,
        settings: AppSettings,
        *,
        registry: ModelRegistry | None = None,
        comfy: ComfyUIBackend | None = None,
        llama: LlamaRuntimeManager | None = None,
        ocr: OCRService | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry or ModelRegistry(Path(settings.model_root))
        self.comfy = comfy or ComfyUIBackend(
            settings.comfy_url,
            root=Path(settings.comfy_root),
            api_key=settings.comfy_api_key,
            remote=settings.comfy_remote,
            timeout=float(settings.analysis_timeout_seconds),
        )
        self._owns_comfy = comfy is None
        self.llama = llama or LlamaRuntimeManager()
        self.ocr = ocr or OCRService(Path(settings.model_root) / "ocr")

    def close(self) -> None:
        self.llama.stop()
        if self._owns_comfy:
            self.comfy.close()

    @staticmethod
    def _notify(progress: Progress | None, message: str, value: float | None) -> None:
        if progress:
            progress(message, value)

    @staticmethod
    def _check_cancel(cancel: Event | None) -> None:
        if cancel and cancel.is_set():
            raise RuntimeError("任务已取消")

    def _comfy_name(self, role: str, path: Path) -> str:
        spec = next(item for item in MODEL_SPECS if item.role == role)
        folder = Path(self.settings.model_root).resolve() / spec.subdir
        try:
            return path.resolve().relative_to(folder).as_posix()
        except ValueError:
            return path.name

    def _ensure_comfy(self) -> bool:
        if self.comfy.is_available():
            return True
        if not self.settings.auto_start_comfy:
            return False
        try:
            self.comfy.start()
            return True
        except (OSError, RuntimeError, TimeoutError, httpx.HTTPError):
            return False

    def run(
        self,
        store: ProjectStore,
        *,
        options: AnalysisOptions | None = None,
        progress: Progress | None = None,
        cancel: Event | None = None,
    ) -> AnalysisResult:
        options = options or AnalysisOptions(max_components=self.settings.max_auto_components)
        task = store.start_task("automatic-separation", "正在识别 UI 结构")
        result = AnalysisResult()
        try:
            self.registry.scan()
            self._check_cancel(cancel)
            self._notify(progress, "读取并分析原始效果图", 0.02)
            with Image.open(store.main_source_path) as opened:
                source = opened.convert("RGBA")

            ocr_report = OCRReport()
            if options.use_ocr:
                self._notify(progress, "识别中英文文字", 0.08)
                ocr_report = self.ocr.recognize(store.main_source_path)
                result.warnings.extend(ocr_report.warnings)
                result.ocr_count = len(ocr_report.texts)

            self._check_cancel(cancel)
            heuristic = detect_ui_candidates(source, max_components=options.max_components)
            vlm: list[ComponentProposal] = []
            if options.use_vlm:
                vlm = self._vlm_proposals(store, progress, result)
            proposals = merge_proposals(vlm, heuristic) if vlm else heuristic
            for text in ocr_report.texts:
                proposals.append(
                    ComponentProposal(
                        name=text.text[:48],
                        kind=LayerKind.TEXT,
                        bounds=clamp_bounds(text.bounds, source.width, source.height),
                        confidence=text.confidence,
                        prompt=f"UI text {text.text}",
                        text=text.text,
                        metadata={"ocr": text},
                    )
                )

            canvas_area = source.width * source.height
            proposals = [
                proposal
                for proposal in proposals
                if proposal.bounds.width * proposal.bounds.height < canvas_area * 0.92
            ]
            proposals.sort(key=lambda item: (item.z_hint, -item.confidence))
            proposals = proposals[: options.max_components]

            layered: list[_LayeredProposal] = []
            if options.use_layered:
                self._check_cancel(cancel)
                layered = self._run_layered(store, options, progress, cancel, result)
                proposals = self._merge_layered_proposals(proposals, layered, options.max_components)

            foreground_prior: Image.Image | None = None
            if options.use_birefnet:
                foreground_prior = self._run_birefnet(store, progress, cancel, result)

            self._check_cancel(cancel)
            result.proposal_count = len(proposals)
            masks = self._segment(store, source, proposals, options, progress, cancel, result)
            created_masks: dict[str, Image.Image] = {}
            name_to_id: dict[str, str] = {}
            self._notify(progress, "融合 Alpha 并建立图层", 0.72)
            for index, (proposal, sam_mask) in enumerate(zip(proposals, masks, strict=False)):
                self._check_cancel(cancel)
                matching = self._matching_layered(proposal, layered)
                mask = fuse_alpha_masks(
                    sam_mask,
                    matching.alpha if matching else None,
                    self._proposal_prior(foreground_prior, proposal.bounds) if foreground_prior else None,
                    source=source,
                )
                if mask_bounds(mask) is None:
                    continue
                if self._duplicates_existing(store, proposal):
                    continue
                confidence = Confidence(
                    semantic=max(0.0, min(1.0, proposal.confidence)),
                    mask=0.88 if "SAM 3.1" in result.used_models else 0.48,
                    alpha=0.82 if matching else 0.62,
                    order=0.65,
                )
                layer = store.add_layer_from_mask(
                    mask,
                    proposal.name,
                    proposal.kind,
                    confidence=confidence,
                    pending_review=confidence.minimum < 0.65,
                )
                layer.notes.append(f"自动拆分任务 {task.id}")
                if proposal.parent_hint:
                    layer.notes.append(f"父层提示：{proposal.parent_hint}")
                if proposal.text:
                    # Raster copy is the hidden reference; the editable text
                    # layer below is what the user exports and edits.
                    layer.visible = False
                    layer.name = f"[原始文字] {proposal.name}"
                    editable = store.add_text_layer(
                        proposal.text,
                        proposal.bounds,
                        proposal.confidence,
                        language=getattr(proposal.metadata.get("ocr"), "language", "unknown"),
                    )
                    editable.text.original_reference_asset = layer.rgba_asset
                    editable.notes.append(f"自动拆分任务 {task.id}")
                    result.created_layer_ids.append(editable.id)
                    name_to_id[proposal.name] = editable.id
                else:
                    name_to_id[proposal.name] = layer.id
                result.created_layer_ids.append(layer.id)
                created_masks[layer.id] = mask.copy()
                self._notify(
                    progress,
                    f"建立图层 {index + 1}/{len(proposals)}",
                    0.72 + 0.20 * (index + 1) / max(1, len(proposals)),
                )

            for proposal in proposals:
                if not proposal.parent_hint or proposal.name not in name_to_id:
                    continue
                parent_id = name_to_id.get(proposal.parent_hint)
                if parent_id:
                    store.manifest.layer(name_to_id[proposal.name]).parent_id = parent_id
            infer_hierarchy(store.manifest.layers)
            conflicts = mark_mask_conflicts(store.manifest.layers, created_masks)
            result.conflicts = len(conflicts)
            self._record_models(store, result.used_models)
            store.finish_task(task, warnings=result.warnings)
            store.save()
            self._notify(progress, "自动拆分完成", 1.0)
            return result
        except Exception as error:
            status = "cancelled" if str(error) == "任务已取消" else "failed"
            store.finish_task(task, status=status, warnings=result.warnings, error=str(error))
            store.save()
            raise
        finally:
            self.llama.stop()

    def _vlm_proposals(
        self,
        store: ProjectStore,
        progress: Progress | None,
        result: AnalysisResult,
    ) -> list[ComponentProposal]:
        model = self.registry.get("qwen3_vl_model")
        mmproj = self.registry.get("qwen3_vl_mmproj")
        if not model or not mmproj:
            result.warnings.append("缺少 Qwen3-VL GGUF/mmproj，结构识别已使用本地候选检测")
            return []
        status = self.llama.validate()
        if not status.available:
            result.warnings.append("内置 llama-server 自检未通过：" + "；".join(status.problems))
            return []
        try:
            self._notify(progress, "启动内置 Qwen3-VL 运行时", 0.14)
            self.llama.start(model, mmproj)
            payload = self.llama.analyze_image(
                store.main_source_path,
                store.manifest.canvas.width,
                store.manifest.canvas.height,
                timeout=float(self.settings.analysis_timeout_seconds),
            )
            result.used_models.append("Qwen3-VL-8B-Instruct Q4_K_M")
            proposals: list[ComponentProposal] = []
            for item in payload.get("components", []):
                try:
                    kind = LayerKind(str(item.get("kind", "unknown")))
                except ValueError:
                    kind = LayerKind.UNKNOWN
                proposals.append(
                    ComponentProposal(
                        name=str(item.get("name") or kind.value),
                        kind=kind,
                        bounds=clamp_bounds(
                            Bounds(
                                x=int(item["x"]),
                                y=int(item["y"]),
                                width=int(item["width"]),
                                height=int(item["height"]),
                            ),
                            store.manifest.canvas.width,
                            store.manifest.canvas.height,
                        ),
                        confidence=float(item.get("confidence", 0.65)),
                        parent_hint=item.get("parent"),
                        z_hint=int(item.get("z", 0)),
                        prompt=str(item.get("prompt") or item.get("name") or kind.value),
                    )
                )
            return proposals
        except (OSError, RuntimeError, TimeoutError, ValueError, KeyError) as error:
            result.warnings.append(f"Qwen3-VL 结构识别失败，已回退本地候选：{error}")
            return []
        finally:
            self.llama.stop()

    def _run_layered(
        self,
        store: ProjectStore,
        options: AnalysisOptions,
        progress: Progress | None,
        cancel: Event | None,
        result: AnalysisResult,
    ) -> list[_LayeredProposal]:
        unet = self.registry.get("qwen_layered")
        clip = self.registry.get("qwen_clip")
        vae = self.registry.get("qwen_layered_vae")
        if not unet or not clip or not vae:
            result.warnings.append("Qwen-Image-Layered FP8 mixed 模型不完整，已跳过 RGBA 分层提案")
            return []
        if not self._ensure_comfy():
            result.warnings.append("ComfyUI 不可用，已跳过 RGBA 分层提案")
            return []
        self._notify(progress, "Qwen-Image-Layered 正在生成 RGBA 提案", 0.26)
        upload_path = store.main_source_path
        temporary = store.root / "cache" / "layered-input.png"
        with Image.open(upload_path) as opened:
            image = opened.convert("RGB")
            scale = options.layered_resolution / max(image.size)
            if scale < 1.0:
                image = image.resize(
                    (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                    Image.Resampling.LANCZOS,
                )
                image.save(temporary)
                upload_path = temporary
        try:
            uploaded = self.comfy.upload_image(upload_path)
            workflow = qwen_layered_workflow(
                uploaded,
                self._comfy_name("qwen_layered", unet),
                self._comfy_name("qwen_clip", clip),
                self._comfy_name("qwen_layered_vae", vae),
                steps=options.layered_steps,
                layers=options.layered_layers,
                seed=0,
            )
            output_dir = store.root / "cache" / f"layered-{uuid4().hex}"
            outputs = self.comfy.run(workflow, output_dir, progress=progress, cancel=cancel)
            candidates: list[_LayeredProposal] = []
            for output in outputs:
                with Image.open(output) as opened:
                    rgba = opened.convert("RGBA").resize(
                        (store.manifest.canvas.width, store.manifest.canvas.height), Image.Resampling.LANCZOS
                    )
                alpha = rgba.getchannel("A")
                bounds = mask_bounds(alpha)
                if bounds and bounds.width * bounds.height > 16:
                    candidates.append(_LayeredProposal(rgba=rgba, alpha=alpha, bounds=bounds))
            if candidates:
                result.used_models.append("Qwen-Image-Layered FP8 mixed")
            return candidates
        except (OSError, RuntimeError, TimeoutError, httpx.HTTPError) as error:
            result.warnings.append(f"RGBA 分层提案失败，继续使用 SAM/本地掩码：{error}")
            return []
        finally:
            self.comfy.free()

    def _run_birefnet(
        self,
        store: ProjectStore,
        progress: Progress | None,
        cancel: Event | None,
        result: AnalysisResult,
    ) -> Image.Image | None:
        model = self.registry.get("birefnet")
        if not model or not self._ensure_comfy():
            return None
        try:
            self._notify(progress, "BiRefNet 正在估计前景边缘", 0.48)
            uploaded = self.comfy.upload_image(store.main_source_path)
            workflow = birefnet_workflow(uploaded, self._comfy_name("birefnet", model))
            outputs = self.comfy.run(
                workflow,
                store.root / "cache" / f"birefnet-{uuid4().hex}",
                progress=progress,
                cancel=cancel,
            )
            if not outputs:
                return None
            with Image.open(outputs[0]) as opened:
                prior = opened.convert("L").resize(
                    (store.manifest.canvas.width, store.manifest.canvas.height), Image.Resampling.BILINEAR
                )
            result.used_models.append("BiRefNet")
            return prior
        except (OSError, RuntimeError, TimeoutError, httpx.HTTPError) as error:
            result.warnings.append(f"BiRefNet 前景先验失败，已继续处理：{error}")
            return None
        finally:
            self.comfy.free()

    @staticmethod
    def _proposal_prior(prior: Image.Image, bounds: Bounds) -> Image.Image:
        window = rectangular_mask(prior.size, bounds, feather=2)
        return ImageChops.multiply(prior.convert("L"), window)

    @staticmethod
    def _merge_layered_proposals(
        proposals: list[ComponentProposal],
        layered: list[_LayeredProposal],
        limit: int,
    ) -> list[ComponentProposal]:
        merged = list(proposals)
        for index, candidate in enumerate(layered):
            if any(bbox_iou(candidate.bounds, proposal.bounds) >= 0.55 for proposal in merged):
                continue
            merged.append(
                ComponentProposal(
                    name=f"分层提案 {index + 1}",
                    kind=LayerKind.UNKNOWN,
                    bounds=candidate.bounds,
                    confidence=0.68,
                    prompt="independent game UI element",
                    z_hint=len(merged),
                )
            )
            if len(merged) >= limit:
                break
        return merged

    @staticmethod
    def _matching_layered(
        proposal: ComponentProposal, candidates: list[_LayeredProposal]
    ) -> _LayeredProposal | None:
        ranked = sorted(candidates, key=lambda item: bbox_iou(proposal.bounds, item.bounds), reverse=True)
        return ranked[0] if ranked and bbox_iou(proposal.bounds, ranked[0].bounds) >= 0.35 else None

    def _segment(
        self,
        store: ProjectStore,
        source: Image.Image,
        proposals: list[ComponentProposal],
        options: AnalysisOptions,
        progress: Progress | None,
        cancel: Event | None,
        result: AnalysisResult,
    ) -> list[Image.Image]:
        checkpoint = self.registry.get("sam31")
        if options.use_sam and checkpoint and self._ensure_comfy() and proposals:
            try:
                self._notify(progress, "SAM 3.1 正在精确分割组件", 0.56)
                uploaded = self.comfy.upload_image(store.main_source_path)
                workflow = sam31_workflow(
                    uploaded,
                    self._comfy_name("sam31", checkpoint),
                    [proposal.bounds.model_dump() for proposal in proposals],
                    threshold=options.sam_threshold,
                    refine_iterations=options.sam_refine_iterations,
                )
                outputs = self.comfy.run(
                    workflow,
                    store.root / "cache" / f"sam-{uuid4().hex}",
                    progress=progress,
                    cancel=cancel,
                )
                masks = []
                for output in outputs:
                    with Image.open(output) as opened:
                        masks.append(opened.convert("L").resize(source.size, Image.Resampling.BILINEAR))
                if masks:
                    result.used_models.append("SAM 3.1")
                    while len(masks) < len(proposals):
                        masks.append(grabcut_mask(source, proposals[len(masks)].bounds))
                    return masks[: len(proposals)]
            except (OSError, RuntimeError, TimeoutError, httpx.HTTPError) as error:
                result.warnings.append(f"SAM 3.1 分割失败，已回退本地 GrabCut：{error}")
            finally:
                self.comfy.free()
        self._notify(progress, "使用本地分割生成可编辑候选", 0.58)
        return [
            rectangular_mask(source.size, proposal.bounds, 1)
            if proposal.kind == LayerKind.TEXT
            else grabcut_mask(source, proposal.bounds)
            for proposal in proposals
        ]

    def refine_layer_mask(
        self,
        store: ProjectStore,
        layer_id: str,
        *,
        bounds: Bounds | None = None,
        positive_points: list[tuple[int, int]] | None = None,
        negative_points: list[tuple[int, int]] | None = None,
        progress: Progress | None = None,
        cancel: Event | None = None,
    ) -> Image.Image:
        layer = store.manifest.layer(layer_id)
        target = bounds or layer.bounds
        checkpoint = self.registry.get("sam31")
        with Image.open(store.main_source_path) as opened:
            source = opened.convert("RGBA")
        if not checkpoint or not self._ensure_comfy():
            return grabcut_mask(source, target)
        try:
            uploaded = self.comfy.upload_image(store.main_source_path)
            workflow = sam31_workflow(
                uploaded,
                self._comfy_name("sam31", checkpoint),
                [target.model_dump()],
                positive_coords=[{"x": x, "y": y} for x, y in positive_points or []],
                negative_coords=[{"x": x, "y": y} for x, y in negative_points or []],
            )
            outputs = self.comfy.run(
                workflow,
                store.root / "cache" / f"sam-refine-{uuid4().hex}",
                progress=progress,
                cancel=cancel,
            )
            if not outputs:
                raise RuntimeError("SAM 3.1 未返回掩码")
            with Image.open(outputs[0]) as opened:
                return opened.convert("L").resize(source.size, Image.Resampling.BILINEAR)
        except (OSError, RuntimeError, TimeoutError, httpx.HTTPError):
            return grabcut_mask(source, target)
        finally:
            self.comfy.free()

    @staticmethod
    def _duplicates_existing(store: ProjectStore, proposal: ComponentProposal) -> bool:
        for layer in store.manifest.layers:
            if layer.kind == LayerKind.BACKGROUND or layer.kind == LayerKind.GROUP:
                continue
            if str(layer.kind) == str(proposal.kind) and bbox_iou(layer.bounds, proposal.bounds) > 0.92:
                return True
        return False

    @staticmethod
    def _record_models(store: ProjectStore, model_names: list[str]) -> None:
        existing = {(profile.role, profile.path) for profile in store.manifest.model_profiles}
        for name in model_names:
            entry = ("analysis", name)
            if entry not in existing:
                store.manifest.model_profiles.append(
                    ModelProfile(role="analysis", path=name, provider="local", version="")
                )
                existing.add(entry)
