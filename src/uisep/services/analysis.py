from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Literal
from uuid import uuid4

import httpx
import numpy as np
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
from uisep.core.proposals import (
    ComponentProposal,
    classify_ui_bounds,
    detect_ui_candidates,
    detect_ui_candidates_dense,
    merge_proposals,
)
from uisep.domain.models import Bounds, Confidence, LayerKind, ModelProfile
from uisep.domain.project import ProjectStore
from uisep.services.comfyui import ComfyUIBackend
from uisep.services.llama_runtime import LlamaRuntimeManager
from uisep.services.model_registry import MODEL_SPECS, ModelRegistry
from uisep.services.ocr import OCRReport, OCRService
from uisep.services.sam2_automatic import (
    Sam2AutomaticMaskService,
    Sam2AutomaticOptions,
)
from uisep.services.workflows import birefnet_workflow, qwen_layered_workflow, sam31_workflow

Progress = Callable[[str, float | None], None]
CandidateMode = Literal["quick", "exhaustive", "hybrid"]
ENGLISH_LAYER_NAMES = {
    LayerKind.BACKGROUND: "Background",
    LayerKind.PANEL: "Panel",
    LayerKind.CONTROL: "Control",
    LayerKind.ICON: "Icon",
    LayerKind.PROGRESS: "Progress Bar",
    LayerKind.BADGE: "Badge",
    LayerKind.DECORATION: "Decoration",
    LayerKind.TEXT: "Text",
    LayerKind.EFFECT: "Effect",
    LayerKind.GROUP: "Layer Group",
    LayerKind.UNKNOWN: "Element",
}


@dataclass(slots=True)
class AnalysisOptions:
    use_ocr: bool = True
    use_vlm: bool = True
    # The first release only performs a coarse split of visible elements.
    # Generative layered decomposition remains available for experiments but
    # must never run as part of the default automatic separation path.
    use_layered: bool = False
    use_sam: bool = True
    use_birefnet: bool = True
    candidate_mode: CandidateMode = "quick"
    max_components: int = 64
    sam_threshold: float = 0.5
    sam_refine_iterations: int = 2
    layered_resolution: int = 1024
    layered_layers: int = 8
    layered_steps: int = 50
    sam2_points_per_crop: int = 32
    sam2_points_per_batch: int = 64
    sam2_crop_layers: int = 1
    sam2_pred_iou_threshold: float = 0.86
    sam2_stability_threshold: float = 0.90
    sam2_minimum_area: int = 64
    sam2_maximum_masks: int = 512


@dataclass(slots=True)
class AnalysisResult:
    created_layer_ids: list[str] = field(default_factory=list)
    proposal_count: int = 0
    ocr_count: int = 0
    conflicts: int = 0
    warnings: list[str] = field(default_factory=list)
    used_models: list[str] = field(default_factory=list)
    candidate_mode: CandidateMode = "quick"


@dataclass(slots=True)
class LayerRecognitionResult:
    name: str
    kind: LayerKind
    confidence: float
    source: str
    warning: str = ""


@dataclass(slots=True)
class _LayeredProposal:
    rgba: Image.Image
    alpha: Image.Image
    bounds: Bounds


@dataclass(slots=True)
class _AutomaticProposal:
    proposal: ComponentProposal
    mask: Image.Image


class AnalysisPipeline:
    def __init__(
        self,
        settings: AppSettings,
        *,
        registry: ModelRegistry | None = None,
        comfy: ComfyUIBackend | None = None,
        llama: LlamaRuntimeManager | None = None,
        ocr: OCRService | None = None,
        sam2: Sam2AutomaticMaskService | None = None,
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
        self.sam2 = sam2 or Sam2AutomaticMaskService(
            Path(settings.comfy_root),
            timeout=float(settings.analysis_timeout_seconds),
        )

    def close(self) -> None:
        self.sam2.cancel()
        self.llama.stop()
        if self._owns_comfy:
            self.comfy.close()

    def recognize_layer(
        self,
        store: ProjectStore,
        layer_id: str,
        *,
        progress: Progress | None = None,
        cancel: Event | None = None,
    ) -> LayerRecognitionResult:
        layer = store.manifest.layer(layer_id)
        if not layer.rgba_asset:
            raise ValueError("图层没有可识别的图像内容")
        image_path = store.absolute(layer.rgba_asset)
        warnings: list[str] = []
        self.registry.scan()
        self._check_cancel(cancel)
        model = self.registry.get("qwen3_vl_model")
        mmproj = self.registry.get("qwen3_vl_mmproj")
        if model and mmproj:
            status = self.llama.validate()
            if status.available:
                try:
                    self._notify(progress, "启动 Qwen3-VL 识别图层内容", 0.15)
                    self.llama.start(model, mmproj)
                    self._check_cancel(cancel)
                    payload = self.llama.analyze_layer(
                        image_path,
                        timeout=float(self.settings.analysis_timeout_seconds),
                    )
                    self._check_cancel(cancel)
                    try:
                        kind = LayerKind(str(payload.get("kind", "unknown")))
                    except ValueError:
                        kind = LayerKind.UNKNOWN
                    name = self._english_layer_name(str(payload.get("name", "")), kind)
                    if name:
                        return LayerRecognitionResult(
                            name=name,
                            kind=kind,
                            confidence=max(0.0, min(1.0, float(payload.get("confidence", 0.65)))),
                            source="Qwen3-VL",
                        )
                    warnings.append("Qwen3-VL 未返回有效名称")
                except (OSError, RuntimeError, TimeoutError, ValueError, KeyError, httpx.HTTPError) as error:
                    if str(error) == "任务已取消":
                        raise
                    warnings.append(f"Qwen3-VL 识别失败：{error}")
                finally:
                    self.llama.stop()
            else:
                warnings.append("内置 llama-server 自检未通过")
        else:
            warnings.append("缺少 Qwen3-VL GGUF/mmproj")

        self._check_cancel(cancel)
        self._notify(progress, "尝试识别图层中的文字", 0.65)
        ocr_report = self.ocr.recognize(image_path)
        self._check_cancel(cancel)
        warnings.extend(ocr_report.warnings)
        texts = [self._clean_layer_name(text.text) for text in ocr_report.texts]
        texts = [text for text in texts if text and text.isascii()]
        if ocr_report.texts:
            name = " ".join(dict.fromkeys(texts))[:48].strip() or ENGLISH_LAYER_NAMES[LayerKind.TEXT]
            confidence = max(text.confidence for text in ocr_report.texts)
            return LayerRecognitionResult(
                name=name,
                kind=LayerKind.TEXT,
                confidence=max(0.0, min(1.0, confidence)),
                source=ocr_report.engine or "OCR",
                warning="；".join(warnings),
            )

        kind = classify_ui_bounds(
            layer.bounds,
            store.manifest.canvas.width,
            store.manifest.canvas.height,
        )
        return LayerRecognitionResult(
            name=ENGLISH_LAYER_NAMES[kind],
            kind=kind,
            confidence=0.35,
            source="本地形状识别",
            warning="；".join(warnings),
        )

    @staticmethod
    def _clean_layer_name(name: str) -> str:
        return " ".join(name.split()).strip(" \"'“”‘’。，、")[:48].strip()

    @classmethod
    def _english_layer_name(cls, name: str, kind: LayerKind) -> str:
        cleaned = cls._clean_layer_name(name)
        if cleaned and cleaned.isascii() and any(character.isalnum() for character in cleaned):
            return cleaned
        return ENGLISH_LAYER_NAMES[kind]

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
        options = options or AnalysisOptions(
            candidate_mode=self.settings.analysis_candidate_mode,
            max_components=self.settings.max_auto_components,
            sam2_points_per_crop=self.settings.sam2_points_per_crop,
            sam2_points_per_batch=self.settings.sam2_points_per_batch,
            sam2_crop_layers=self.settings.sam2_crop_layers,
            sam2_pred_iou_threshold=self.settings.sam2_pred_iou_threshold,
            sam2_stability_threshold=self.settings.sam2_stability_threshold,
            sam2_minimum_area=self.settings.sam2_minimum_area,
            sam2_maximum_masks=self.settings.sam2_maximum_masks,
        )
        task = store.start_task("automatic-separation", "正在识别 UI 结构")
        result = AnalysisResult(candidate_mode=options.candidate_mode)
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
            heuristic: list[ComponentProposal] = []
            dense: list[ComponentProposal] = []
            if options.candidate_mode in {"quick", "hybrid"}:
                heuristic = detect_ui_candidates(source, max_components=options.max_components)
            vlm: list[ComponentProposal] = []
            if options.use_vlm:
                vlm = self._vlm_proposals(store, progress, result)
            automatic: list[_AutomaticProposal] = []
            if options.candidate_mode in {"exhaustive", "hybrid"}:
                self._check_cancel(cancel)
                automatic = self._run_sam2_automatic(
                    store,
                    options,
                    progress,
                    cancel,
                    result,
                )
                if not automatic:
                    self._notify(progress, "SAM2.1 不可用，回退全图结构扫描", 0.34)
                    scan_limit = min(768, max(options.max_components * 3, options.max_components))
                    dense = detect_ui_candidates_dense(source, max_components=scan_limit)
            exhaustive = [item.proposal for item in automatic] if automatic else dense
            proposals = self._candidate_proposals(
                options.candidate_mode,
                vlm=vlm,
                heuristic=heuristic,
                dense=exhaustive,
            )
            if not proposals and options.candidate_mode != "quick":
                result.warnings.append("全量扫描未找到候选，已回退快速本地检测")
                proposals = detect_ui_candidates(source, max_components=options.max_components)
            for text in ocr_report.texts:
                proposals.append(
                    ComponentProposal(
                        name=text.text[:48],
                        kind=LayerKind.TEXT,
                        bounds=clamp_bounds(text.bounds, source.width, source.height),
                        confidence=text.confidence,
                        prompt=f"UI text {text.text}",
                        text=text.text,
                        metadata={"ocr": text, "source": "ocr"},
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
            masks = self._segment(
                store,
                source,
                proposals,
                automatic,
                options,
                progress,
                cancel,
                result,
            )
            proposals, masks = self._deduplicate_segmented(proposals, masks, options.max_components)
            result.proposal_count = len(proposals)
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
                    mask=max(
                        0.0,
                        min(1.0, float(proposal.metadata.get("mask_score", 0.48))),
                    ),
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
                        metadata={"source": "qwen3-vl"},
                    )
                )
            return proposals
        except (OSError, RuntimeError, TimeoutError, ValueError, KeyError) as error:
            result.warnings.append(f"Qwen3-VL 结构识别失败，已回退本地候选：{error}")
            return []
        finally:
            self.llama.stop()

    def _run_sam2_automatic(
        self,
        store: ProjectStore,
        options: AnalysisOptions,
        progress: Progress | None,
        cancel: Event | None,
        result: AnalysisResult,
    ) -> list[_AutomaticProposal]:
        checkpoint = self.registry.get("sam2_automatic")
        if checkpoint is None:
            result.warnings.append(
                "缺少 SAM 2.1 Hiera Large，全量模式已回退本地图像扫描；"
                "可在“设置与模型 → 模型管理”中下载"
            )
            return []

        self._notify(progress, "准备 SAM2.1 官方自动掩码生成", 0.18)

        def mapped_progress(message: str, value: float | None) -> None:
            mapped = None if value is None else 0.18 + 0.20 * max(0.0, min(1.0, value))
            self._notify(progress, message, mapped)

        try:
            masks = self.sam2.generate(
                checkpoint,
                store.main_source_path,
                store.root / "cache" / f"sam2-auto-{uuid4().hex}",
                options=Sam2AutomaticOptions(
                    points_per_crop=options.sam2_points_per_crop,
                    points_per_batch=options.sam2_points_per_batch,
                    crop_layers=options.sam2_crop_layers,
                    pred_iou_threshold=options.sam2_pred_iou_threshold,
                    stability_threshold=options.sam2_stability_threshold,
                    minimum_area=options.sam2_minimum_area,
                    maximum_masks=options.sam2_maximum_masks,
                ),
                progress=mapped_progress,
                cancel=cancel,
            )
        except (OSError, RuntimeError, TimeoutError, ValueError) as error:
            if str(error) == "任务已取消":
                raise
            result.warnings.append(f"SAM2.1 自动掩码失败，已回退本地图像扫描：{error}")
            return []

        proposals: list[_AutomaticProposal] = []
        for index, candidate in enumerate(masks, start=1):
            proposal = ComponentProposal(
                name=f"SAM2 区域 {index}",
                kind=classify_ui_bounds(
                    candidate.bounds,
                    store.manifest.canvas.width,
                    store.manifest.canvas.height,
                ),
                bounds=candidate.bounds,
                confidence=max(0.45, candidate.score),
                z_hint=index,
                prompt="visible game UI element",
                metadata={
                    "source": "sam2.1-automatic",
                    "mask_model": "sam2.1",
                    "mask_score": candidate.score,
                    "mask_area": candidate.area,
                },
            )
            proposals.append(_AutomaticProposal(proposal=proposal, mask=candidate.mask))
        if proposals:
            result.used_models.append("SAM 2.1 Hiera Large Automatic Mask Generator")
        else:
            result.warnings.append("SAM2.1 没有生成通过阈值的掩码，已回退本地图像扫描")
        return proposals

    @staticmethod
    def _bounds_match_score(first: Bounds, second: Bounds) -> float:
        left = max(first.x, second.x)
        top = max(first.y, second.y)
        right = min(first.right, second.right)
        bottom = min(first.bottom, second.bottom)
        intersection = max(0, right - left) * max(0, bottom - top)
        if not intersection:
            return 0.0
        first_area = first.width * first.height
        second_area = second.width * second.height
        containment = intersection / max(1, min(first_area, second_area))
        return max(bbox_iou(first, second), containment * 0.8)

    @classmethod
    def _label_exhaustive_proposals(
        cls,
        proposals: list[ComponentProposal],
        semantics: list[ComponentProposal],
    ) -> list[ComponentProposal]:
        labelled = list(proposals)
        claimed: set[int] = set()
        for semantic in sorted(semantics, key=lambda item: item.confidence, reverse=True):
            ranked = sorted(
                (
                    (cls._bounds_match_score(semantic.bounds, proposal.bounds), index)
                    for index, proposal in enumerate(labelled)
                    if index not in claimed
                ),
                reverse=True,
            )
            if not ranked or ranked[0][0] < 0.45:
                continue
            _, index = ranked[0]
            target = labelled[index]
            target.name = semantic.name
            target.kind = semantic.kind
            target.confidence = max(target.confidence, semantic.confidence)
            target.parent_hint = semantic.parent_hint
            target.z_hint = semantic.z_hint
            target.prompt = semantic.prompt
            target.metadata["semantic_source"] = "qwen3-vl"
            claimed.add(index)
        return labelled

    @staticmethod
    def _candidate_proposals(
        mode: CandidateMode,
        *,
        vlm: list[ComponentProposal],
        heuristic: list[ComponentProposal],
        dense: list[ComponentProposal],
    ) -> list[ComponentProposal]:
        if mode == "quick":
            return (
                merge_proposals(vlm, heuristic, preserve_primary=True)
                if vlm
                else list(heuristic)
            )
        if mode == "exhaustive":
            return AnalysisPipeline._label_exhaustive_proposals(dense, vlm)

        proposals = (
            merge_proposals(vlm, heuristic, preserve_primary=True)
            if vlm
            else list(heuristic)
        )
        return merge_proposals(
            proposals,
            dense,
            iou_threshold=0.55,
            preserve_primary=True,
        )

    @staticmethod
    def _deduplicate_segmented(
        proposals: list[ComponentProposal],
        masks: list[Image.Image],
        limit: int,
    ) -> tuple[list[ComponentProposal], list[Image.Image]]:
        if not proposals or not masks:
            return [], []

        width, height = masks[0].size
        scale = min(1.0, 256.0 / max(width, height))
        preview_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        accepted: list[tuple[int, ComponentProposal, Image.Image, np.ndarray, int]] = []
        for index, (proposal, mask) in enumerate(zip(proposals, masks, strict=False)):
            preview = np.asarray(
                mask.convert("L").resize(preview_size, Image.Resampling.NEAREST)
            ) > 127
            pixels = int(preview.sum())
            if pixels == 0:
                continue
            duplicate = False
            for _, previous_proposal, _, previous, previous_pixels in accepted:
                if bbox_iou(proposal.bounds, previous_proposal.bounds) < 0.35:
                    continue
                intersection = int(np.logical_and(preview, previous).sum())
                if not intersection:
                    continue
                union = pixels + previous_pixels - intersection
                if intersection / max(1, union) >= 0.86:
                    duplicate = True
                    break
            if duplicate:
                continue
            accepted.append((index, proposal, mask, preview, pixels))
            if len(accepted) >= limit:
                break

        accepted.sort(key=lambda item: item[0])
        return (
            [item[1] for item in accepted],
            [item[2] for item in accepted],
        )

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
                    metadata={"source": "qwen-layered"},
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
        automatic: list[_AutomaticProposal],
        options: AnalysisOptions,
        progress: Progress | None,
        cancel: Event | None,
        result: AnalysisResult,
    ) -> list[Image.Image]:
        checkpoint = self.registry.get("sam31")
        masks: list[Image.Image | None] = [None] * len(proposals)
        for index, proposal in enumerate(proposals):
            if proposal.kind == LayerKind.TEXT:
                masks[index] = rectangular_mask(source.size, proposal.bounds, 1)
                proposal.metadata["mask_model"] = "ocr-box"
                proposal.metadata["mask_score"] = proposal.confidence

        claimed_automatic: set[int] = set()
        for proposal_index, proposal in enumerate(proposals):
            if masks[proposal_index] is not None:
                continue
            ranked = sorted(
                (
                    (self._bounds_match_score(proposal.bounds, item.proposal.bounds), index)
                    for index, item in enumerate(automatic)
                    if index not in claimed_automatic
                ),
                reverse=True,
            )
            if not ranked or ranked[0][0] < 0.45:
                continue
            _, automatic_index = ranked[0]
            item = automatic[automatic_index]
            masks[proposal_index] = item.mask.copy()
            proposal.metadata["mask_model"] = "sam2.1"
            proposal.metadata["mask_score"] = item.proposal.metadata.get(
                "mask_score",
                item.proposal.confidence,
            )
            claimed_automatic.add(automatic_index)

        sam_indices = [
            index
            for index, proposal in enumerate(proposals)
            if proposal.kind != LayerKind.TEXT and masks[index] is None
        ]
        if options.use_sam and checkpoint and self._ensure_comfy() and sam_indices:
            completed = 0
            batch_size = 24
            try:
                uploaded = self.comfy.upload_image(store.main_source_path)

                def progress_for(offset: int, length: int) -> Progress:
                    def callback(message: str, value: float | None) -> None:
                        mapped = None
                        if value is not None:
                            mapped = 0.54 + 0.16 * (
                                offset + float(value) * length
                            ) / max(1, len(sam_indices))
                        self._notify(progress, message, mapped)

                    return callback

                for start in range(0, len(sam_indices), batch_size):
                    self._check_cancel(cancel)
                    batch_indices = sam_indices[start : start + batch_size]
                    batch_number = start // batch_size + 1
                    batch_count = (len(sam_indices) + batch_size - 1) // batch_size
                    self._notify(
                        progress,
                        f"SAM 3.1 全图候选精确分割 {batch_number}/{batch_count}",
                        0.54 + 0.16 * completed / max(1, len(sam_indices)),
                    )
                    workflow = sam31_workflow(
                        uploaded,
                        self._comfy_name("sam31", checkpoint),
                        [proposals[index].bounds.model_dump() for index in batch_indices],
                        threshold=options.sam_threshold,
                        refine_iterations=options.sam_refine_iterations,
                    )

                    outputs = self.comfy.run(
                        workflow,
                        store.root / "cache" / f"sam-{uuid4().hex}",
                        progress=progress_for(completed, len(batch_indices)),
                        cancel=cancel,
                    )
                    for proposal_index, output in zip(batch_indices, outputs, strict=False):
                        with Image.open(output) as opened:
                            masks[proposal_index] = opened.convert("L").resize(
                                source.size,
                                Image.Resampling.BILINEAR,
                            )
                        proposals[proposal_index].metadata["mask_model"] = "sam3.1"
                        proposals[proposal_index].metadata["mask_score"] = 0.88
                    completed += len(batch_indices)
                if any(masks[index] is not None for index in sam_indices):
                    result.used_models.append("SAM 3.1")
            except (OSError, RuntimeError, TimeoutError, httpx.HTTPError) as error:
                result.warnings.append(f"SAM 3.1 分割未全部完成，缺失候选已回退本地 GrabCut：{error}")
            finally:
                self.comfy.free()
        elif options.use_sam and sam_indices:
            if not checkpoint:
                result.warnings.append("缺少 SAM 3.1 checkpoint，全量候选已使用本地 GrabCut")
            else:
                result.warnings.append("ComfyUI 不可用，全量候选已使用本地 GrabCut")

        missing = [index for index, mask in enumerate(masks) if mask is None]
        if missing:
            self._notify(progress, "使用本地分割补齐候选", 0.70)
            for index in missing:
                self._check_cancel(cancel)
                masks[index] = grabcut_mask(source, proposals[index].bounds)
                proposals[index].metadata["mask_model"] = "grabcut"
                proposals[index].metadata["mask_score"] = 0.48
        return [mask for mask in masks if mask is not None]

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
            sam_mask = grabcut_mask(source, target)
        else:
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
                    sam_mask = opened.convert("L").resize(source.size, Image.Resampling.BILINEAR)
            except (OSError, RuntimeError, TimeoutError, httpx.HTTPError):
                sam_mask = grabcut_mask(source, target)
            finally:
                self.comfy.free()

        self._check_cancel(cancel)
        alpha_result = AnalysisResult()
        foreground_prior = self._run_birefnet(store, progress, cancel, alpha_result)
        self._notify(progress, "融合 SAM、前景先验与软 Alpha", 0.92)
        return fuse_alpha_masks(
            sam_mask,
            foreground_prior=self._proposal_prior(foreground_prior, target)
            if foreground_prior is not None
            else None,
            source=source,
        )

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
