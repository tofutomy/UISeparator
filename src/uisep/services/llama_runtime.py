from __future__ import annotations

import atexit
import base64
import ctypes
import hashlib
import json
import os
import secrets
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event, RLock
from typing import Any

import httpx

from uisep.paths import app_data_root, runtime_root


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _WindowsJob:
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_TERMINATE = 0x0001

    class _BasicLimit(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            (name, ctypes.c_ulonglong)
            for name in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )
        ]

    class _ExtendedLimit(ctypes.Structure):
        pass

    _ExtendedLimit._fields_ = [
        ("BasicLimitInformation", _BasicLimit),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]

    def __init__(self) -> None:
        self.handle: int | None = None
        if os.name != "nt":
            return
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            return
        info = self._ExtendedLimit()
        info.BasicLimitInformation.LimitFlags = self.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(
            ctypes.c_void_p(handle),
            self.JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        ):
            kernel32.CloseHandle(ctypes.c_void_p(handle))
            return
        self.handle = int(handle)

    def assign(self, pid: int) -> None:
        if not self.handle or os.name != "nt":
            return
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        process = kernel32.OpenProcess(self.PROCESS_SET_QUOTA | self.PROCESS_TERMINATE, False, pid)
        if process:
            kernel32.AssignProcessToJobObject(ctypes.c_void_p(self.handle), ctypes.c_void_p(process))
            kernel32.CloseHandle(ctypes.c_void_p(process))

    def close(self) -> None:
        if self.handle and os.name == "nt":
            ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(self.handle))
            self.handle = None


@dataclass(slots=True)
class RuntimeStatus:
    available: bool
    version: str
    executable: Path
    problems: list[str]
    running: bool = False
    mode: str = "stopped"


UI_TREE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "components": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": [
                            "background",
                            "panel",
                            "control",
                            "icon",
                            "progress",
                            "badge",
                            "decoration",
                            "text",
                            "effect",
                            "unknown",
                        ],
                    },
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "width": {"type": "integer", "minimum": 1},
                    "height": {"type": "integer", "minimum": 1},
                    "parent": {"type": ["string", "null"]},
                    "z": {"type": "integer"},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "prompt": {"type": "string"},
                },
                "required": [
                    "name",
                    "kind",
                    "x",
                    "y",
                    "width",
                    "height",
                    "parent",
                    "z",
                    "confidence",
                    "prompt",
                ],
            },
        }
    },
    "required": ["components"],
}

LAYER_CONTENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string"},
        "kind": {
            "type": "string",
            "enum": [
                "background",
                "panel",
                "control",
                "icon",
                "progress",
                "badge",
                "decoration",
                "text",
                "effect",
                "unknown",
            ],
        },
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["name", "kind", "confidence"],
}


class LlamaRuntimeManager:
    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or runtime_root() / "llama" / "win-x64-cuda12").resolve()
        self.executable = self.root / "llama-server.exe"
        self.process: subprocess.Popen[bytes] | None = None
        self._job: _WindowsJob | None = None
        self._log = None
        self._state_lock = RLock()
        self._cancel_start = Event()
        self.base_url = ""
        self.api_key = ""
        atexit.register(self.stop)

    def validate(self, verify_hashes: bool = True) -> RuntimeStatus:
        problems: list[str] = []
        manifest_path = self.root / "manifest.json"
        version = "unknown"
        if not manifest_path.exists():
            problems.append("缺少 manifest.json")
            return RuntimeStatus(False, version, self.executable, problems, self.is_running)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        version = str(manifest.get("version", "unknown"))
        version_path = self.root / "VERSION"
        if version_path.exists():
            declared = version_path.read_text(encoding="ascii", errors="replace").splitlines()
            if not declared or declared[0].strip() != version:
                problems.append("VERSION 与运行时清单版本不匹配")
        for name in manifest.get("requiredFiles", []):
            if not (self.root / name).is_file():
                problems.append(f"缺少运行时文件：{name}")
        files_path = self.root / "files.json"
        if verify_hashes and files_path.exists():
            files = json.loads(files_path.read_text(encoding="utf-8-sig"))
            if files.get("runtimeVersion") != version:
                problems.append("运行时哈希清单版本不匹配")
            for item in files.get("files", []):
                path = self.root / item["name"]
                if not path.exists() or _sha256(path).lower() != str(item["sha256"]).lower():
                    problems.append(f"运行时文件校验失败：{item['name']}")
        elif verify_hashes and self.executable.exists():
            problems.append("缺少 files.json，无法完成 SHA256 自检")
        return RuntimeStatus(not problems, version, self.executable, problems, self.is_running)

    @property
    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self, model: Path, mmproj: Path, timeout: float = 90.0) -> RuntimeStatus:
        self.stop()
        self._cancel_start.clear()
        status = self.validate()
        if not status.available:
            raise RuntimeError("；".join(status.problems))
        if not model.is_file() or not mmproj.is_file():
            raise FileNotFoundError("Qwen3-VL 模型或 mmproj 不存在")
        failures: list[str] = []
        for gpu_layers, mode in ((999, "cuda"), (0, "cpu")):
            if self._cancel_start.is_set():
                raise RuntimeError("llama-server 启动已取消")
            try:
                result = self._start_once(model, mmproj, gpu_layers, timeout)
                result.mode = mode
                return result
            except (OSError, RuntimeError, TimeoutError) as error:
                failures.append(f"{mode}: {error}")
                self._stop_process(mark_cancel=False)
        raise RuntimeError("llama-server CUDA 与 CPU 回退均失败：" + "；".join(failures))

    def _start_once(
        self,
        model: Path,
        mmproj: Path,
        gpu_layers: int,
        timeout: float,
    ) -> RuntimeStatus:
        port = _free_port()
        api_key = secrets.token_urlsafe(32)
        base_url = f"http://127.0.0.1:{port}"
        logs = app_data_root() / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        log = (logs / "llama-server.log").open("ab")
        command = [
            str(self.executable),
            "-m",
            str(model),
            "--mmproj",
            str(mmproj),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            "8192",
            "--n-gpu-layers",
            str(gpu_layers),
            "--api-key",
            api_key,
            "--no-webui",
        ]
        env = os.environ.copy()
        env["PATH"] = str(self.root) + os.pathsep + env.get("PATH", "")
        creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        process = subprocess.Popen(
            command,
            cwd=self.root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=creation_flags,
        )
        job = _WindowsJob()
        job.assign(process.pid)
        with self._state_lock:
            self.process = process
            self._job = job
            self._log = log
            self.api_key = api_key
            self.base_url = base_url
        deadline = time.monotonic() + timeout
        last_error = ""
        while time.monotonic() < deadline:
            if self._cancel_start.is_set():
                raise RuntimeError("llama-server 启动已取消")
            if process.poll() is not None:
                raise RuntimeError(f"llama-server 提前退出，代码 {process.returncode}")
            try:
                response = httpx.get(
                    f"{base_url}/health",
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=2.0,
                )
                if response.status_code == 200:
                    return self.validate(verify_hashes=False)
            except httpx.HTTPError as error:
                last_error = str(error)
            time.sleep(0.4)
        raise TimeoutError(f"llama-server 启动超时：{last_error}")

    def stop(self) -> None:
        self._stop_process(mark_cancel=True)

    def _stop_process(self, *, mark_cancel: bool) -> None:
        if mark_cancel:
            self._cancel_start.set()
        with self._state_lock:
            process, self.process = self.process, None
            job, self._job = self._job, None
            log, self._log = self._log, None
            self.base_url = ""
            self.api_key = ""
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        if job:
            job.close()
        if log:
            log.close()

    def _analyze_image_json(
        self,
        image: Path,
        prompt: str,
        schema_name: str,
        schema: dict[str, Any],
        *,
        max_tokens: int,
        timeout: float,
    ) -> dict[str, Any]:
        if not self.is_running:
            raise RuntimeError("llama-server 未运行")
        mime = "image/png" if image.suffix.lower() == ".png" else "image/jpeg"
        encoded = base64.b64encode(image.read_bytes()).decode("ascii")
        payload = {
            "model": "qwen3-vl",
            "temperature": 0.1,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
                    ],
                }
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
        }
        response = httpx.post(
            f"{self.base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0]
            if content.startswith("json"):
                content = content[4:].lstrip()
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise ValueError("VLM 响应不是 JSON 对象")
        return parsed

    def identify_image(
        self,
        image: Path,
        prompt: str,
        schema_name: str,
        schema: dict[str, Any],
        *,
        max_tokens: int = 256,
        timeout: float = 180.0,
    ) -> dict[str, Any]:
        """通用视觉识别入口，供主程序之外的独立工具（如批量重命名）复用。"""
        return self._analyze_image_json(
            image,
            prompt,
            schema_name,
            schema,
            max_tokens=max_tokens,
            timeout=timeout,
        )

    def analyze_image(
        self,
        image: Path,
        width: int,
        height: int,
        timeout: float = 180.0,
    ) -> dict[str, Any]:
        prompt = (
            f"分析这张 {width}x{height} 游戏 UI 效果图。列出所有独立可导出的视觉组件，"
            "包括背景、面板、按钮、图标、进度条、文字、装饰和发光特效。"
            "坐标必须使用原图左上角像素坐标；避免把同一组件重复列出；parent 使用父组件名称或 null。"
        )
        parsed = self._analyze_image_json(
            image,
            prompt,
            "ui_tree",
            UI_TREE_SCHEMA,
            max_tokens=4096,
            timeout=timeout,
        )
        if not isinstance(parsed.get("components"), list):
            raise ValueError("VLM 响应缺少 components")
        return parsed

    def analyze_layer(self, image: Path, timeout: float = 180.0) -> dict[str, Any]:
        prompt = (
            "This is one visual element extracted from a game UI; transparent pixels are not part "
            "of the element. Identify its specific content and return a concise English layer name "
            "in Title Case using ASCII characters only, preferably 2-6 words describing its purpose "
            "or visible content. Translate non-English visible text by meaning instead of copying it. "
            "Do not use placeholders such as Layer, Manual Selection, or Unknown Element, and do not "
            "add a number. Choose the closest UI kind and provide a confidence score."
        )
        parsed = self._analyze_image_json(
            image,
            prompt,
            "layer_content",
            LAYER_CONTENT_SCHEMA,
            max_tokens=256,
            timeout=timeout,
        )
        if not str(parsed.get("name", "")).strip():
            raise ValueError("VLM 响应缺少图层名称")
        return parsed
