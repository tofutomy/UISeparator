import json
from pathlib import Path

from uisep.services.llama_runtime import LAYER_CONTENT_SCHEMA, LlamaRuntimeManager
from uisep.services.model_registry import ModelRegistry


def test_model_registry_scans_comfy_layout(tmp_path: Path) -> None:
    files = {
        "checkpoints/sam3.1_ui.safetensors": b"sam",
        "checkpoints/sam2.1-hiera-large/model.safetensors": b"sam2",
        "checkpoints/sam2.1-hiera-large/config.json": b"{}",
        "checkpoints/sam2.1-hiera-large/processor_config.json": b"{}",
        "diffusion_models/qwen_image_layered_bf16.safetensors": b"legacy-layered",
        "diffusion_models/qwen_image_layered_fp8mixed.safetensors": b"layered",
        "vae/qwen_image_layered_vae.safetensors": b"vae",
        "LLM/Qwen3VL-8B-Instruct-Q4_K_M.gguf": b"llm",
        "LLM/mmproj-Qwen3VL-8B-Instruct-F16.gguf": b"projector",
    }
    for relative, data in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    registry = ModelRegistry(tmp_path)
    assert registry.get("sam31").name == "sam3.1_ui.safetensors"
    assert registry.get("sam2_automatic").name == "model.safetensors"
    assert registry.get("qwen_layered").name == "qwen_image_layered_fp8mixed.safetensors"
    assert registry.get("qwen_layered_bf16").name == "qwen_image_layered_bf16.safetensors"
    assert registry.get("qwen3_vl_mmproj") is not None


def test_runtime_self_check_uses_per_file_hashes(tmp_path: Path) -> None:
    (tmp_path / "llama-server.exe").write_bytes(b"server")
    (tmp_path / "LICENSE").write_text("MIT", encoding="utf-8")
    manifest = {"version": "test", "requiredFiles": ["llama-server.exe", "LICENSE"]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    import hashlib

    files = {
        "runtimeVersion": "test",
        "files": [
            {"name": "llama-server.exe", "sha256": hashlib.sha256(b"server").hexdigest()},
            {"name": "LICENSE", "sha256": hashlib.sha256(b"MIT").hexdigest()},
        ],
    }
    (tmp_path / "files.json").write_text(json.dumps(files), encoding="utf-8")
    manager = LlamaRuntimeManager(tmp_path)
    assert manager.validate().available
    (tmp_path / "llama-server.exe").write_bytes(b"tampered")
    status = manager.validate()
    assert not status.available
    assert any("校验失败" in problem for problem in status.problems)


def test_layer_content_request_uses_strict_single_layer_schema(
    tmp_path: Path, monkeypatch
) -> None:
    image = tmp_path / "layer.png"
    image.write_bytes(b"png")
    manager = LlamaRuntimeManager(tmp_path)
    manager.process = type("Process", (), {"poll": lambda self: None})()
    manager.base_url = "http://127.0.0.1:1234"
    manager.api_key = "test"
    captured = {}

    class Response:
        def raise_for_status(self) -> None:
            pass

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"name":"Start Button","kind":"control","confidence":0.92}'
                        }
                    }
                ]
            }

    def post(_url, **kwargs):
        captured.update(kwargs["json"])
        return Response()

    monkeypatch.setattr("uisep.services.llama_runtime.httpx.post", post)

    result = manager.analyze_layer(image)
    manager.process = None

    assert result["name"] == "Start Button"
    assert "English layer name" in captured["messages"][0]["content"][0]["text"]
    assert "ASCII characters only" in captured["messages"][0]["content"][0]["text"]
    assert captured["response_format"]["json_schema"]["schema"] == LAYER_CONTENT_SCHEMA
    assert captured["max_tokens"] == 256
