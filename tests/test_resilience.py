from pathlib import Path

import httpx
import pytest

from uisep.services.comfyui import ComfyUIBackend
from uisep.services.ocr import OCRService


def test_ocr_missing_models_never_imports_runtime(tmp_path: Path, monkeypatch) -> None:
    service = OCRService(tmp_path / "ocr")

    def explode(_self):
        raise AssertionError("OCR runtime should not be imported before weights exist")

    monkeypatch.setattr(OCRService, "available", property(explode))
    report = service.recognize(tmp_path / "missing.png")
    assert "缺少 PP-OCRv6" in report.warnings[0]


def test_comfy_validation_error_includes_node_detail(tmp_path: Path) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            request=request,
            json={
                "error": {"message": "Prompt outputs failed validation"},
                "node_errors": {
                    "3": {
                        "errors": [
                            {
                                "message": "Bad linked input",
                                "details": "bboxes",
                            }
                        ]
                    }
                },
            },
        )

    backend = ComfyUIBackend("http://comfy.invalid", remote=True)
    backend._client.close()
    backend._client = httpx.Client(transport=httpx.MockTransport(respond))
    try:
        with pytest.raises(RuntimeError, match="节点 3: Bad linked input（bboxes）"):
            backend.submit({"1": {"class_type": "SaveImage", "inputs": {}}})
    finally:
        backend.close()
