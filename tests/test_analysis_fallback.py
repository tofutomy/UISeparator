from pathlib import Path

from tests.helpers import make_ui
from uisep.config import AppSettings
from uisep.domain.project import ProjectStore
from uisep.services.analysis import AnalysisOptions, AnalysisPipeline
from uisep.services.ocr import OCRReport, OCRText


class StubOCR:
    def recognize(self, _image):
        return OCRReport(
            texts=[OCRText("PLAY", [(64, 82), (124, 82), (124, 104), (64, 104)], 0.95, "en")],
            engine="stub",
        )


def test_full_local_fallback_creates_editable_project(tmp_path: Path) -> None:
    source = make_ui(tmp_path / "input.png")
    store = ProjectStore.create(tmp_path / "test.uisep", source)
    settings = AppSettings(
        comfy_root=str(tmp_path / "missing-comfy"),
        model_root=str(tmp_path / "models"),
        auto_start_comfy=False,
    )
    pipeline = AnalysisPipeline(settings, ocr=StubOCR())
    try:
        result = pipeline.run(
            store,
            options=AnalysisOptions(use_vlm=False, use_layered=False, use_sam=False, max_components=16),
        )
    finally:
        pipeline.close()
    assert result.created_layer_ids
    assert any(layer.text and layer.text.content == "PLAY" for layer in store.manifest.layers)
    assert (store.root / "project.json").exists()
