from __future__ import annotations

import secrets
from collections.abc import Callable
from pathlib import Path
from threading import Event

from PIL import Image

from uisep.config import AppSettings
from uisep.core.image_ops import composite_inside_mask
from uisep.domain.models import Confidence, GenerationRecord, LayerKind
from uisep.domain.project import ProjectStore
from uisep.services.comfyui import ComfyUIBackend
from uisep.services.model_registry import MODEL_SPECS, ModelRegistry
from uisep.services.workflows import qwen_edit_workflow, qwen_inpaint_workflow

Progress = Callable[[str, float | None], None]


class GenerationService:
    def __init__(
        self,
        settings: AppSettings,
        *,
        registry: ModelRegistry | None = None,
        comfy: ComfyUIBackend | None = None,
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

    def close(self) -> None:
        if self._owns_comfy:
            self.comfy.close()

    def _name(self, role: str, path: Path) -> str:
        spec = next(item for item in MODEL_SPECS if item.role == role)
        folder = Path(self.settings.model_root).resolve() / spec.subdir
        try:
            return path.resolve().relative_to(folder).as_posix()
        except ValueError:
            return path.name

    def _start(self) -> None:
        if self.comfy.is_available():
            return
        if not self.settings.auto_start_comfy:
            raise RuntimeError("ComfyUI 未运行")
        self.comfy.start()

    def inpaint_background(
        self,
        store: ProjectStore,
        mask: Image.Image,
        prompt: str,
        *,
        seed: int | None = None,
        progress: Progress | None = None,
        cancel: Event | None = None,
    ) -> GenerationRecord:
        self.registry.scan()
        unet = self.registry.get("qwen_image")
        clip = self.registry.get("qwen_clip")
        vae = self.registry.get("qwen_vae")
        controlnet = self.registry.get("qwen_inpaint_controlnet")
        if not all((unet, clip, vae, controlnet)):
            raise RuntimeError("背景补全模型不完整，请先在模型管理器中补齐 Qwen Image/ControlNet/VAE/编码器")
        chosen_seed = int(seed if seed is not None else secrets.randbelow(2**31 - 1))
        record = GenerationRecord(
            operation="background-inpaint",
            provider="ComfyUI",
            model=unet.name,
            workflow_version="qwen-inpaint-v1",
            prompt=prompt,
            seed=chosen_seed,
            status="running",
        )
        store.add_generation(record)
        folder = store.root / "generated" / record.id
        folder.mkdir(parents=True, exist_ok=True)
        mask_path = folder / "mask.png"
        mask.convert("L").resize(
            (store.manifest.canvas.width, store.manifest.canvas.height), Image.Resampling.NEAREST
        ).save(mask_path)
        record.mask_asset = store.relative(mask_path)
        try:
            self._start()
            image_name = self.comfy.upload_image(store.main_source_path)
            mask_name = self.comfy.upload_image(mask_path)
            workflow = qwen_inpaint_workflow(
                image_name,
                mask_name,
                self._name("qwen_image", unet),
                self._name("qwen_clip", clip),
                self._name("qwen_vae", vae),
                self._name("qwen_inpaint_controlnet", controlnet),
                prompt=prompt,
                seed=chosen_seed,
            )
            record.parameters = {"steps": 20, "cfg": 2.5, "expand": 8, "blurRadius": 4}
            outputs = self.comfy.run(workflow, folder / "raw", progress=progress, cancel=cancel)
            if not outputs:
                raise RuntimeError("ComfyUI 未返回背景补全结果")
            with Image.open(store.main_source_path) as original, Image.open(outputs[0]) as generated:
                candidate = composite_inside_mask(original, generated, mask)
            candidate_path = folder / "candidate.png"
            candidate.save(candidate_path)
            record.output_assets = [store.relative(candidate_path)]
            record.status = "completed"
            store.save()
            return record
        except Exception as error:
            record.status = "cancelled" if str(error) == "任务已取消" else "failed"
            record.parameters["error"] = str(error)
            store.save()
            raise
        finally:
            self.comfy.free()

    def complete_element(
        self,
        store: ProjectStore,
        layer_id: str,
        allowed_mask: Image.Image,
        prompt: str,
        *,
        seed: int | None = None,
        progress: Progress | None = None,
        cancel: Event | None = None,
    ) -> GenerationRecord:
        self.registry.scan()
        unet = self.registry.get("qwen_edit")
        clip = self.registry.get("qwen_clip")
        vae = self.registry.get("qwen_vae")
        if not all((unet, clip, vae)):
            raise RuntimeError("元素补全模型不完整，请先补齐 Qwen Image Edit/VAE/编码器")
        layer = store.manifest.layer(layer_id)
        chosen_seed = int(seed if seed is not None else secrets.randbelow(2**31 - 1))
        record = GenerationRecord(
            operation="element-completion",
            provider="ComfyUI",
            model=unet.name,
            workflow_version="qwen-edit-2511-v1",
            prompt=prompt,
            seed=chosen_seed,
            status="running",
            parameters={"layerId": layer_id, "steps": 40, "cfg": 4.0},
        )
        store.add_generation(record)
        folder = store.root / "generated" / record.id
        folder.mkdir(parents=True, exist_ok=True)
        mask_path = folder / "mask.png"
        allowed_mask.convert("L").resize(
            (store.manifest.canvas.width, store.manifest.canvas.height), Image.Resampling.NEAREST
        ).save(mask_path)
        record.mask_asset = store.relative(mask_path)
        try:
            self._start()
            image_name = self.comfy.upload_image(store.main_source_path)
            workflow = qwen_edit_workflow(
                image_name,
                self._name("qwen_edit", unet),
                self._name("qwen_clip", clip),
                self._name("qwen_vae", vae),
                prompt=prompt,
                seed=chosen_seed,
            )
            outputs = self.comfy.run(workflow, folder / "raw", progress=progress, cancel=cancel)
            if not outputs:
                raise RuntimeError("ComfyUI 未返回元素补全结果")
            with Image.open(store.main_source_path) as original, Image.open(outputs[0]) as generated:
                candidate = composite_inside_mask(original, generated, allowed_mask)
            candidate_path = folder / "candidate.png"
            candidate.save(candidate_path)
            record.output_assets = [store.relative(candidate_path)]
            record.status = "completed"
            layer.generation_ids.append(record.id)
            store.save()
            return record
        except Exception as error:
            record.status = "cancelled" if str(error) == "任务已取消" else "failed"
            record.parameters["error"] = str(error)
            store.save()
            raise
        finally:
            self.comfy.free()

    @staticmethod
    def accept_candidate(store: ProjectStore, generation_id: str, *, visible: bool = True):
        record = next(item for item in store.manifest.generations if item.id == generation_id)
        if record.status != "completed" or not record.output_assets:
            raise RuntimeError("生成候选尚未完成")
        with Image.open(store.absolute(record.output_assets[0])) as opened:
            image = opened.convert("RGBA")
        layer = store.add_layer_from_rgba(
            image,
            "生成候选 - " + record.operation,
            LayerKind.BACKGROUND if record.operation == "background-inpaint" else LayerKind.UNKNOWN,
            confidence=Confidence(semantic=0.5, mask=1.0, alpha=1.0, order=0.5),
            visible=visible,
            pending_review=True,
        )
        layer.generation_ids.append(record.id)
        layer.notes.append("生成内容，不代表原始隐藏素材")
        store.save()
        return layer
