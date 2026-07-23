from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from PIL import Image

from uisep.domain.models import Bounds
from uisep.paths import resource_path
from uisep.services.llama_runtime import _WindowsJob

Progress = Callable[[str, float | None], None]


@dataclass(frozen=True, slots=True)
class Sam2AutomaticOptions:
    points_per_crop: int = 32
    points_per_batch: int = 64
    crop_layers: int = 1
    pred_iou_threshold: float = 0.86
    stability_threshold: float = 0.90
    minimum_area: int = 64
    maximum_masks: int = 512


@dataclass(slots=True)
class Sam2AutomaticMask:
    mask: Image.Image
    bounds: Bounds
    score: float
    area: int


@dataclass(frozen=True, slots=True)
class Sam2RuntimeStatus:
    available: bool
    python: Path
    problems: tuple[str, ...] = ()


class Sam2AutomaticMaskService:
    """Run official SAM2.1 automatic mask generation in an isolated GPU process."""

    def __init__(
        self,
        comfy_root: Path,
        *,
        timeout: float = 900.0,
        python: Path | None = None,
        worker: Path | None = None,
    ) -> None:
        self.comfy_root = comfy_root.expanduser().resolve()
        self.timeout = timeout
        self.python = python.resolve() if python else self._find_python()
        self.worker = (worker or resource_path("workers", "sam2_worker.py")).resolve()
        self._process: subprocess.Popen[str] | None = None
        self._job: _WindowsJob | None = None

    def _find_python(self) -> Path:
        candidates = [
            self.comfy_root.parent / "python_embeded" / "python.exe",
            self.comfy_root.parent / "python" / "python.exe",
            self.comfy_root.parent / "venv" / "Scripts" / "python.exe",
            self.comfy_root / ".venv" / "Scripts" / "python.exe",
        ]
        if not getattr(sys, "frozen", False):
            candidates.append(Path(sys.executable))
        return next((candidate for candidate in candidates if candidate.is_file()), candidates[0])

    def validate(self, model_path: Path | None = None) -> Sam2RuntimeStatus:
        problems: list[str] = []
        if not self.python.is_file():
            problems.append("找不到 ComfyUI 的 GPU Python 运行时")
        if not self.worker.is_file():
            problems.append("便携包缺少 SAM2.1 工作脚本")
        if model_path is not None:
            model_dir = model_path if model_path.is_dir() else model_path.parent
            for filename in ("config.json", "processor_config.json", "model.safetensors"):
                if not (model_dir / filename).is_file():
                    problems.append(f"SAM2.1 模型缺少 {filename}")
        return Sam2RuntimeStatus(not problems, self.python, tuple(problems))

    def cancel(self) -> None:
        process = self._process
        if process and process.poll() is None:
            process.terminate()

    @staticmethod
    def _emit(progress: Progress | None, message: str, value: float | None) -> None:
        if progress:
            progress(message, value)

    def generate(
        self,
        model_path: Path,
        image_path: Path,
        output_dir: Path,
        *,
        options: Sam2AutomaticOptions | None = None,
        progress: Progress | None = None,
        cancel: Event | None = None,
    ) -> list[Sam2AutomaticMask]:
        options = options or Sam2AutomaticOptions()
        status = self.validate(model_path)
        if not status.available:
            raise RuntimeError("；".join(status.problems))
        model_dir = model_path if model_path.is_dir() else model_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        command = [
            str(self.python),
            str(self.worker),
            "--model-dir",
            str(model_dir),
            "--input",
            str(image_path.resolve()),
            "--output-dir",
            str(output_dir.resolve()),
            "--points-per-crop",
            str(options.points_per_crop),
            "--points-per-batch",
            str(options.points_per_batch),
            "--crop-layers",
            str(options.crop_layers),
            "--pred-iou-threshold",
            str(options.pred_iou_threshold),
            "--stability-threshold",
            str(options.stability_threshold),
            "--minimum-area",
            str(options.minimum_area),
            "--maximum-masks",
            str(options.maximum_masks),
        ]
        env = os.environ.copy()
        env.update(
            {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "PYTHONUTF8": "1",
            }
        )
        creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        process = subprocess.Popen(
            command,
            cwd=output_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creation_flags,
        )
        job = _WindowsJob()
        job.assign(process.pid)
        self._process = process
        self._job = job
        lines: queue.Queue[str | None] = queue.Queue()

        def read_output() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                lines.put(line.rstrip())
            lines.put(None)

        reader = threading.Thread(target=read_output, name="sam2-output", daemon=True)
        reader.start()
        deadline = time.monotonic() + self.timeout
        manifest_path: Path | None = None
        errors: list[str] = []
        recent_output: list[str] = []
        stream_closed = False
        try:
            while process.poll() is None or not stream_closed:
                if cancel and cancel.is_set():
                    process.terminate()
                    raise RuntimeError("任务已取消")
                if time.monotonic() >= deadline:
                    process.terminate()
                    raise TimeoutError("SAM2.1 全量分割超时")
                try:
                    line = lines.get(timeout=0.2)
                except queue.Empty:
                    continue
                if line is None:
                    stream_closed = True
                    continue
                if not line:
                    continue
                recent_output.append(line)
                recent_output = recent_output[-12:]
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event_type = event.get("type")
                if event_type == "progress":
                    value = event.get("value")
                    self._emit(
                        progress,
                        str(event.get("message") or "SAM2.1 正在处理"),
                        float(value) if value is not None else None,
                    )
                elif event_type == "result":
                    manifest_path = Path(str(event["manifest"])).resolve()
                elif event_type == "error":
                    errors.append(str(event.get("message") or "SAM2.1 工作进程失败"))
                    trace = str(event.get("traceback") or "").strip().splitlines()
                    if trace:
                        errors.append("\n".join(trace[-4:]))

            return_code = process.wait(timeout=5)
            if return_code != 0:
                detail = "；".join(errors) or "\n".join(recent_output[-6:])
                raise RuntimeError(f"SAM2.1 工作进程退出代码 {return_code}：{detail}")
            if manifest_path is None:
                manifest_path = output_dir.resolve() / "manifest.json"
            if not manifest_path.is_file() or output_dir.resolve() not in manifest_path.parents:
                raise RuntimeError("SAM2.1 未生成有效结果清单")
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            masks: list[Sam2AutomaticMask] = []
            for item in payload.get("masks", []):
                mask_path = (output_dir / str(item["file"])).resolve()
                if output_dir.resolve() not in mask_path.parents or not mask_path.is_file():
                    continue
                with Image.open(mask_path) as opened:
                    mask = opened.convert("L").copy()
                bounds = Bounds.model_validate(item["bounds"])
                masks.append(
                    Sam2AutomaticMask(
                        mask=mask,
                        bounds=bounds,
                        score=max(0.0, min(1.0, float(item.get("score", 0.0)))),
                        area=max(0, int(item.get("area", 0))),
                    )
                )
            return masks
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
            reader.join(timeout=1)
            job.close()
            self._process = None
            self._job = None
