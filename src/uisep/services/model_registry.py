from __future__ import annotations

import fnmatch
import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from uisep.paths import resource_path


@dataclass(frozen=True, slots=True)
class ModelSpec:
    role: str
    label: str
    subdir: str
    patterns: tuple[str, ...]
    required: bool = True


@dataclass(slots=True)
class ModelStatus:
    spec: ModelSpec
    path: Path | None

    @property
    def available(self) -> bool:
        return self.path is not None and self.path.is_file()


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec("sam31", "SAM 3.1", "checkpoints", ("*sam3.1*.safetensors", "*sam31*.safetensors")),
    ModelSpec(
        "sam2_automatic",
        "SAM 2.1 Hiera Large（全量分割）",
        "checkpoints/sam2.1-hiera-large",
        ("model.safetensors",),
        False,
    ),
    ModelSpec("birefnet", "BiRefNet", "background_removal", ("*birefnet*.safetensors",), False),
    ModelSpec(
        "qwen_layered",
        "Qwen Image Layered FP8 mixed（实验性，初拆不使用）",
        "diffusion_models",
        ("*qwen*image*layered*fp8mixed*.safetensors", "*qwen*image*layered*fp8*.safetensors"),
        False,
    ),
    ModelSpec(
        "qwen_layered_bf16",
        "Qwen Image Layered BF16（旧版兼容）",
        "diffusion_models",
        ("*qwen*image*layered*bf16*.safetensors",),
        False,
    ),
    ModelSpec(
        "qwen_layered_vae",
        "Qwen Image Layered VAE（实验性）",
        "vae",
        ("*qwen*layered*vae*.safetensors",),
        False,
    ),
    ModelSpec(
        "qwen_image",
        "Qwen Image",
        "diffusion_models",
        ("*qwen*image*2512*.safetensors", "qwen_image_fp8*.safetensors"),
    ),
    ModelSpec(
        "qwen_edit",
        "Qwen Image Edit 2511",
        "diffusion_models",
        ("*qwen*image*edit*2511*.safetensors", "*Qwen*Image*Edit*2511*.safetensors"),
    ),
    ModelSpec("qwen_clip", "Qwen image text encoder", "text_encoders", ("qwen_2.5_vl_7b*.safetensors",)),
    ModelSpec("qwen_vae", "Qwen image VAE", "vae", ("qwen_image_vae*.safetensors",)),
    ModelSpec(
        "qwen_inpaint_controlnet",
        "Qwen inpainting ControlNet",
        "controlnet",
        ("*Qwen*Image*ControlNet*Inpaint*.safetensors", "*Qwen*Image*Inpainting*.safetensors"),
    ),
    ModelSpec(
        "qwen_lightning", "Qwen Lightning LoRA", "loras", ("*Qwen*Image*Lightning*4step*.safetensors",), False
    ),
    ModelSpec(
        "qwen3_vl_model", "Qwen3-VL 8B GGUF", "LLM", ("*Qwen3*VL*8B*Q4_K_M*.gguf", "*Qwen3VL*8B*Q4_K_M*.gguf")
    ),
    ModelSpec(
        "qwen3_vl_mmproj",
        "Qwen3-VL projector",
        "LLM",
        ("*mmproj*Qwen3*VL*8B*F16*.gguf", "*mmproj*Qwen3VL*8B*F16*.gguf"),
    ),
    ModelSpec(
        "ppocr_v6_det",
        "PP-OCRv6 text detection",
        "ocr/detection",
        ("inference.json", "config.json", "*.pdmodel", "model.safetensors"),
    ),
    ModelSpec(
        "ppocr_v6_rec",
        "PP-OCRv6 text recognition",
        "ocr/recognition",
        ("inference.json", "config.json", "*.pdmodel", "model.safetensors"),
    ),
)


class ModelRegistry:
    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self._statuses: dict[str, ModelStatus] = {}

    def scan(self) -> dict[str, ModelStatus]:
        statuses: dict[str, ModelStatus] = {}
        for spec in MODEL_SPECS:
            folder = self.root / spec.subdir
            match = self._first_match(folder, spec.patterns)
            statuses[spec.role] = ModelStatus(spec=spec, path=match)
        self._statuses = statuses
        return statuses

    @staticmethod
    def _first_match(folder: Path, patterns: tuple[str, ...]) -> Path | None:
        if not folder.exists():
            return None
        files = sorted(
            (path for path in folder.rglob("*") if path.is_file()), key=lambda item: item.name.lower()
        )
        for pattern in patterns:
            lowered = pattern.lower()
            for path in files:
                if fnmatch.fnmatch(path.name.lower(), lowered):
                    return path
        return None

    def get(self, role: str) -> Path | None:
        if not self._statuses:
            self.scan()
        status = self._statuses.get(role)
        return status.path if status and status.available else None

    def report(self) -> list[dict[str, object]]:
        if not self._statuses:
            self.scan()
        return [
            {
                "role": role,
                "label": status.spec.label,
                "required": status.spec.required,
                "available": status.available,
                "path": str(status.path) if status.path else None,
            }
            for role, status in self._statuses.items()
        ]

    def missing_required(self) -> list[ModelStatus]:
        if not self._statuses:
            self.scan()
        return [status for status in self._statuses.values() if status.spec.required and not status.available]


class ModelDownloadManager:
    def __init__(self, model_root: Path) -> None:
        self.model_root = model_root.resolve()
        payload = json.loads(resource_path("model_manifest.json").read_text(encoding="utf-8"))
        self.entries: dict[str, dict[str, object]] = {entry["role"]: entry for entry in payload["models"]}

    def downloadable(self, role: str) -> bool:
        return role in self.entries

    def entry(self, role: str) -> dict[str, object]:
        return dict(self.entries[role])

    def download(self, role: str, progress: Callable[[str], None] | None = None) -> Path:
        entry = self.entries[role]
        if progress:
            progress(f"正在下载 {entry['label']}")
        if entry.get("snapshot"):
            target = self.model_root / str(entry["subdir"]) / str(entry["targetDir"])
            target.mkdir(parents=True, exist_ok=True)
            allow_patterns = entry.get("allowPatterns")
            snapshot_download(
                repo_id=str(entry["repoId"]),
                local_dir=target,
                resume_download=True,
                allow_patterns=(
                    [str(pattern) for pattern in allow_patterns]
                    if isinstance(allow_patterns, list)
                    else None
                ),
            )
            if progress:
                progress(f"已安装 {entry['label']}")
            return target
        cached = Path(
            hf_hub_download(
                repo_id=str(entry["repoId"]),
                filename=str(entry["filename"]),
                resume_download=True,
            )
        )
        target_name = str(entry.get("targetName") or Path(str(entry["filename"])).name)
        target = self.model_root / str(entry["subdir"]) / target_name
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(target.suffix + ".part")
        shutil.copy2(cached, temp)
        temp.replace(target)
        if progress:
            progress(f"已安装 {entry['label']}")
        return target
