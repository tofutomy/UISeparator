from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from uisep.paths import app_data_root

DEFAULT_COMFY_ROOT = Path(r"I:\Stable diffusion\ComfyUI-aki-v3\ComfyUI")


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
    last_project_directory: str = ""


class SettingsStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (app_data_root() / "settings.json")

    def load(self) -> AppSettings:
        if not self.path.exists():
            return AppSettings()
        try:
            return AppSettings.model_validate_json(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return AppSettings()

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
