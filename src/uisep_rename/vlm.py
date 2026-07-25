"""Qwen3-VL 图片内容识别：复用主程序的内置 llama-server 运行时与模型清单。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from uisep.config import SettingsStore
from uisep.services.llama_runtime import LlamaRuntimeManager
from uisep.services.model_registry import ModelRegistry

Progress = Callable[[str, float | None], None]

NAME_PROMPT = (
    "Identify the main subject of this image and return a concise file name in English "
    "snake_case: lowercase ASCII words joined by underscores, 2-5 words, describing the "
    "visible content or purpose. Do not include numbering, a file extension, or generic "
    "words such as image or picture."
)

NAME_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
    "additionalProperties": False,
}


@dataclass(slots=True)
class IdentifyResult:
    proposals: dict[Path, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class ImageIdentifier:
    def __init__(
        self,
        *,
        model_root: Path | None = None,
        model: Path | None = None,
        mmproj: Path | None = None,
        llama: LlamaRuntimeManager | None = None,
    ) -> None:
        self.model_root = model_root
        self.model = model
        self.mmproj = mmproj
        self.llama = llama or LlamaRuntimeManager()

    def _resolve_model(self) -> tuple[Path, Path]:
        if self.model and self.mmproj:
            return self.model, self.mmproj
        root = self.model_root or Path(SettingsStore().load().model_root)
        registry = ModelRegistry(root)
        model = registry.get("qwen3_vl_model")
        mmproj = registry.get("qwen3_vl_mmproj")
        if not model or not mmproj:
            raise FileNotFoundError(f"未找到 Qwen3-VL GGUF/mmproj，请检查模型目录：{root / 'LLM'}")
        return model, mmproj

    def identify(self, images: list[Path], progress: Progress | None = None) -> IdentifyResult:
        result = IdentifyResult()
        if not images:
            return result
        model, mmproj = self._resolve_model()
        self.llama.start(model, mmproj)
        try:
            total = len(images)
            for index, image in enumerate(images, start=1):
                if progress:
                    progress(f"识别 {image.name}（{index}/{total}）", index / total)
                try:
                    parsed = self.llama.identify_image(
                        image,
                        NAME_PROMPT,
                        "image_name",
                        NAME_SCHEMA,
                        max_tokens=64,
                        timeout=120.0,
                    )
                    name = str(parsed.get("name", "")).strip()
                except Exception as error:  # 单图失败不中断整批
                    result.warnings.append(f"{image.name}：识别失败（{error}），保留原名")
                    continue
                if name:
                    result.proposals[image] = name
                else:
                    result.warnings.append(f"{image.name}：未返回有效名称，保留原名")
        finally:
            self.llama.stop()
        return result
