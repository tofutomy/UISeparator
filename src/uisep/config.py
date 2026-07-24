from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from uisep.paths import legacy_settings_paths, settings_path

DEFAULT_COMFY_ROOT = Path(r"I:\Stable diffusion\ComfyUI-aki-v3\ComfyUI")
AnalysisCandidateMode = Literal["quick", "exhaustive", "hybrid"]


class AppSettings(BaseModel):
    comfy_root: str = str(DEFAULT_COMFY_ROOT)
    model_root: str = str(DEFAULT_COMFY_ROOT / "models")
    comfy_url: str = "http://127.0.0.1:8188"
    comfy_remote: bool = False
    comfy_api_key: str = ""
    auto_start_comfy: bool = True
    qwen_vl_model: str = ""
    qwen_vl_mmproj: str = ""
    sam_checkpoint: str = "sam3.1_multiplex_fp16.safetensors"
    layered_unet: str = "qwen_image_layered_fp8mixed.safetensors"
    layered_vae: str = "qwen_image_layered_vae.safetensors"
    qwen_clip: str = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
    qwen_vae: str = "qwen_image_vae.safetensors"
    qwen_image_unet: str = "qwen_image_2512_fp8_e4m3fn.safetensors"
    qwen_edit_unet: str = "Qwen-Image-Edit-2511-FP8_e4m3fn.safetensors"
    qwen_inpaint_controlnet: str = "Qwen-Image-InstantX-ControlNet-Inpainting.safetensors"
    qwen_lightning_lora: str = "Qwen-Image-Lightning-4steps-V1.0.safetensors"
    analysis_timeout_seconds: int = Field(default=600, ge=30, le=3600)
    autosave_seconds: int = Field(default=20, ge=5, le=600)
    max_auto_components: int = Field(default=64, ge=4, le=256)
    analysis_candidate_mode: AnalysisCandidateMode = "quick"
    sam2_points_per_crop: int = Field(default=32, ge=8, le=64)
    sam2_points_per_batch: int = Field(default=64, ge=1, le=256)
    sam2_crop_layers: int = Field(default=1, ge=0, le=2)
    sam2_pred_iou_threshold: float = Field(default=0.86, ge=0.0, le=1.0)
    sam2_stability_threshold: float = Field(default=0.90, ge=0.0, le=1.0)
    sam2_minimum_area: int = Field(default=64, ge=1, le=65536)
    sam2_maximum_masks: int = Field(default=512, ge=16, le=2048)
    brush_size: int = Field(default=24, ge=1, le=256)
    last_project_directory: str = ""


class SettingsStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or settings_path()
        self._migrate_legacy = path is None

    def load(self) -> AppSettings:
        if self.path.exists():
            loaded = self._load_from(self.path)
            return loaded or AppSettings()
        if self._migrate_legacy:
            candidates = sorted(
                (path for path in legacy_settings_paths() if path.exists()),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            for candidate in candidates:
                loaded = self._load_from(candidate)
                if loaded is None:
                    continue
                try:
                    self.save(loaded)
                except OSError:
                    pass
                return loaded
        return AppSettings()

    @staticmethod
    def _load_from(path: Path) -> AppSettings | None:
        try:
            return AppSettings.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def save(self, settings: AppSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
        temp.replace(self.path)

    def as_safe_dict(self, settings: AppSettings) -> dict[str, object]:
        payload = json.loads(settings.model_dump_json())
        if payload.get("comfy_api_key"):
            payload["comfy_api_key"] = "***"
        return payload
