from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event
from urllib.parse import urlencode, urlparse
from uuid import uuid4

import httpx

from uisep.paths import app_data_root
from uisep.services.workflows import Workflow, required_node_types

ProgressCallback = Callable[[str, float | None], None]


class ComfyUIBackend:
    def __init__(
        self,
        base_url: str,
        *,
        root: Path | None = None,
        api_key: str = "",
        remote: bool = False,
        timeout: float = 600.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.root = root.resolve() if root else None
        self.api_key = api_key
        self.remote = remote
        self.timeout = timeout
        self.client_id = str(uuid4())
        self.process: subprocess.Popen[bytes] | None = None
        self._log = None
        self._client = httpx.Client(headers=self._headers(), timeout=30.0)

    def _headers(self) -> dict[str, str]:
        return {"X-API-Key": self.api_key} if self.api_key else {}

    def close(self) -> None:
        self.stop()
        self._client.close()

    def probe(self) -> dict[str, object]:
        response = self._client.get(f"{self.base_url}/system_stats", timeout=4.0)
        response.raise_for_status()
        payload = response.json()
        return {
            "available": True,
            "url": self.base_url,
            "remote": self.remote,
            "system": payload,
            "startedByApp": self.process is not None,
        }

    def is_available(self) -> bool:
        try:
            self.probe()
            return True
        except (httpx.HTTPError, ValueError):
            return False

    def capabilities(self) -> set[str]:
        response = self._client.get(f"{self.base_url}/object_info", timeout=20.0)
        response.raise_for_status()
        return set(response.json())

    def validate_workflow(self, workflow: Workflow) -> list[str]:
        try:
            available = self.capabilities()
        except httpx.HTTPError as error:
            return [f"无法读取 ComfyUI 节点：{error}"]
        return sorted(required_node_types(workflow) - available)

    def start(self, timeout: float = 60.0) -> None:
        if self.remote or self.is_available():
            return
        if not self.root or not (self.root / "main.py").exists():
            raise FileNotFoundError("ComfyUI 根目录或 main.py 不存在")
        parsed = urlparse(self.base_url)
        if parsed.hostname not in {"127.0.0.1", "localhost"}:
            raise ValueError("自动启动的 ComfyUI 必须绑定本机回环地址")
        port = parsed.port or 8188
        python = self._find_python()
        log_dir = app_data_root() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self._log = (log_dir / "comfyui.log").open("ab")
        command = [
            str(python),
            str(self.root / "main.py"),
            "--listen",
            "127.0.0.1",
            "--port",
            str(port),
            "--disable-auto-launch",
        ]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.process = subprocess.Popen(
            command,
            cwd=self.root,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"ComfyUI 启动失败，退出代码 {self.process.returncode}")
            if self.is_available():
                return
            time.sleep(0.5)
        self.stop()
        raise TimeoutError("ComfyUI 启动超时")

    def _find_python(self) -> Path:
        assert self.root is not None
        candidates = [
            self.root.parent / "python_embeded" / "python.exe",
            self.root.parent / "python" / "python.exe",
            self.root.parent / "venv" / "Scripts" / "python.exe",
            self.root / ".venv" / "Scripts" / "python.exe",
            Path(sys.executable),
        ]
        return next((candidate for candidate in candidates if candidate.is_file()), Path(sys.executable))

    def stop(self) -> None:
        process, self.process = self.process, None
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
        if self._log:
            self._log.close()
            self._log = None

    def upload_image(self, path: Path, *, subfolder: str = "uisep") -> str:
        name = f"{uuid4().hex}-{path.name}"
        with path.open("rb") as stream:
            response = self._client.post(
                f"{self.base_url}/upload/image",
                data={"type": "input", "subfolder": subfolder, "overwrite": "true"},
                files={"image": (name, stream, "application/octet-stream")},
                timeout=120.0,
            )
        self._raise_for_response(response, "上传图片")
        payload = response.json()
        folder = str(payload.get("subfolder", subfolder)).strip("/\\")
        return f"{folder}/{payload.get('name', name)}" if folder else str(payload.get("name", name))

    def submit(self, workflow: Workflow) -> str:
        payload = {"prompt": workflow, "client_id": self.client_id}
        response = self._client.post(f"{self.base_url}/prompt", json=payload, timeout=30.0)
        if response.status_code == 404:
            response = self._client.post(f"{self.base_url}/api/prompt", json=payload, timeout=30.0)
        self._raise_for_response(response, "提交工作流")
        body = response.json()
        if body.get("node_errors"):
            raise RuntimeError(
                f"ComfyUI 工作流校验失败：{json.dumps(body['node_errors'], ensure_ascii=False)}"
            )
        prompt_id = body.get("prompt_id") or body.get("job_id")
        if not prompt_id:
            raise RuntimeError("ComfyUI 未返回任务 ID")
        return str(prompt_id)

    @staticmethod
    def _raise_for_response(response: httpx.Response, operation: str) -> None:
        if not response.is_error:
            return
        try:
            body = response.json()
        except (ValueError, TypeError):
            body = None
        details: list[str] = []
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict) and error.get("message"):
                details.append(str(error["message"]))
            node_errors = body.get("node_errors")
            if isinstance(node_errors, dict):
                for node_id, payload in node_errors.items():
                    if not isinstance(payload, dict):
                        continue
                    for item in payload.get("errors", []):
                        if not isinstance(item, dict):
                            continue
                        message = str(item.get("message") or item.get("type") or "节点校验失败")
                        field = str(item.get("details") or "").strip()
                        details.append(f"节点 {node_id}: {message}" + (f"（{field}）" if field else ""))
        if not details:
            text = response.text.strip().replace("\n", " ")
            details.append(text[:500] if text else response.reason_phrase)
        raise RuntimeError(
            f"ComfyUI {operation}失败（HTTP {response.status_code}）：" + "；".join(details[:8])
        )

    def wait(
        self,
        prompt_id: str,
        *,
        progress: ProgressCallback | None = None,
        cancel: Event | None = None,
    ) -> dict[str, object]:
        # Prefer the native WebSocket stream for responsive node/step progress.
        # Some reverse proxies disable upgrades, so the HTTP queue/history loop
        # remains the compatible fallback and source of the final output record.
        self._wait_websocket(prompt_id, progress=progress, cancel=cancel)
        deadline = time.monotonic() + self.timeout
        last_progress = -1.0
        while time.monotonic() < deadline:
            if cancel and cancel.is_set():
                self.cancel()
                raise RuntimeError("任务已取消")
            history = self._history(prompt_id)
            if history:
                status = history.get("status", {}) if isinstance(history, dict) else {}
                status_text = str(status.get("status_str", ""))
                if status_text == "error":
                    raise RuntimeError(f"ComfyUI 执行失败：{status}")
                if history.get("outputs"):
                    if progress:
                        progress("ComfyUI 任务完成", 1.0)
                    return history
            queue = self.queue()
            running = queue.get("queue_running", [])
            pending = queue.get("queue_pending", [])
            in_queue = any(str(item[1]) == prompt_id for item in running + pending if len(item) > 1)
            value = 0.5 if any(str(item[1]) == prompt_id for item in running if len(item) > 1) else 0.1
            if progress and (value != last_progress or not in_queue):
                progress("ComfyUI 正在推理" if in_queue else "等待 ComfyUI 输出", value)
                last_progress = value
            time.sleep(0.75)
        raise TimeoutError(f"ComfyUI 任务超时：{prompt_id}")

    def _wait_websocket(
        self,
        prompt_id: str,
        *,
        progress: ProgressCallback | None,
        cancel: Event | None,
    ) -> None:
        try:
            from websockets.sync.client import connect
        except ImportError:
            return
        parsed = urlparse(self.base_url)
        scheme = "wss" if parsed.scheme == "https" else "ws"
        port = f":{parsed.port}" if parsed.port else ""
        endpoint = f"{scheme}://{parsed.hostname}{port}/ws?clientId={self.client_id}"
        headers = self._headers() or None
        deadline = time.monotonic() + min(self.timeout, 30.0)
        try:
            with connect(endpoint, additional_headers=headers, open_timeout=3.0, close_timeout=1.0) as socket:
                while time.monotonic() < deadline:
                    if cancel and cancel.is_set():
                        self.cancel()
                        raise RuntimeError("任务已取消")
                    try:
                        message = socket.recv(timeout=1.0)
                    except TimeoutError:
                        continue
                    if not isinstance(message, str):
                        continue
                    payload = json.loads(message)
                    data = payload.get("data", {})
                    event = payload.get("type")
                    if event == "progress" and str(data.get("prompt_id", prompt_id)) == prompt_id:
                        maximum = max(1, int(data.get("max", 1)))
                        value = min(0.99, max(0.0, int(data.get("value", 0)) / maximum))
                        if progress:
                            progress("ComfyUI 正在推理", value)
                    elif event == "executing" and str(data.get("prompt_id", "")) == prompt_id:
                        if data.get("node") is None:
                            return
                        if progress:
                            progress(f"ComfyUI 节点 {data.get('node')}", None)
                    elif event == "execution_error" and str(data.get("prompt_id", "")) == prompt_id:
                        raise RuntimeError(f"ComfyUI 执行失败：{data}")
        except RuntimeError:
            raise
        except Exception:
            # WebSocket support is an optimisation.  Standard ComfyUI HTTP
            # history remains authoritative and works through more proxies.
            return

    def _history(self, prompt_id: str) -> dict[str, object]:
        response = self._client.get(f"{self.base_url}/history/{prompt_id}", timeout=10.0)
        if response.status_code == 404:
            return {}
        response.raise_for_status()
        body = response.json()
        return body.get(prompt_id, body) if isinstance(body, dict) else {}

    def queue(self) -> dict[str, list[object]]:
        response = self._client.get(f"{self.base_url}/queue", timeout=10.0)
        response.raise_for_status()
        return response.json()

    def download_outputs(self, history: dict[str, object], destination: Path) -> list[Path]:
        destination.mkdir(parents=True, exist_ok=True)
        downloaded: list[Path] = []
        outputs = history.get("outputs", {}) if isinstance(history, dict) else {}
        images: list[dict[str, object]] = []
        for node in outputs.values():
            if not isinstance(node, dict):
                continue
            images.extend(image for image in node.get("images", []) if isinstance(image, dict))
        for image in sorted(images, key=lambda item: str(item.get("filename", ""))):
            query = urlencode(
                {
                    "filename": image["filename"],
                    "subfolder": image.get("subfolder", ""),
                    "type": image.get("type", "output"),
                }
            )
            response = self._client.get(f"{self.base_url}/view?{query}", timeout=120.0)
            response.raise_for_status()
            target = destination / f"{len(downloaded):03d}-{Path(str(image['filename'])).name}"
            target.write_bytes(response.content)
            downloaded.append(target)
        return downloaded

    def run(
        self,
        workflow: Workflow,
        destination: Path,
        *,
        progress: ProgressCallback | None = None,
        cancel: Event | None = None,
    ) -> list[Path]:
        missing = self.validate_workflow(workflow)
        if missing:
            raise RuntimeError(f"ComfyUI 缺少节点：{', '.join(missing)}")
        prompt_id = self.submit(workflow)
        history = self.wait(prompt_id, progress=progress, cancel=cancel)
        return self.download_outputs(history, destination)

    def cancel(self) -> None:
        try:
            self._client.post(f"{self.base_url}/interrupt", json={}, timeout=5.0).raise_for_status()
        except httpx.HTTPError:
            pass

    def free(self) -> None:
        try:
            self._client.post(
                f"{self.base_url}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=15.0,
            ).raise_for_status()
        except httpx.HTTPError:
            pass
