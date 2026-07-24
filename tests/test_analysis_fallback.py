from pathlib import Path

from PIL import Image, ImageDraw

from tests.helpers import make_ui
from uisep.config import AppSettings
from uisep.core.proposals import ComponentProposal
from uisep.domain.models import Bounds, LayerKind
from uisep.domain.project import ProjectStore
from uisep.services.analysis import AnalysisOptions, AnalysisPipeline
from uisep.services.ocr import OCRReport, OCRText
from uisep.services.sam2_automatic import Sam2AutomaticMask


class StubOCR:
    def recognize(self, _image):
        return OCRReport(
            texts=[OCRText("PLAY", [(64, 82), (124, 82), (124, 104), (64, 104)], 0.95, "en")],
            engine="stub",
        )


class StubChineseOCR:
    def recognize(self, _image):
        return OCRReport(
            texts=[OCRText("开始", [(64, 82), (124, 82), (124, 104), (64, 104)], 0.95, "zh")],
            engine="stub",
        )


class StubSam2:
    def generate(self, _model, image_path, _output, **_kwargs):
        with Image.open(image_path) as image:
            mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).ellipse((28, 34, 64, 70), fill=255)
        return [
            Sam2AutomaticMask(
                mask=mask,
                bounds=Bounds(x=28, y=34, width=37, height=37),
                score=0.94,
                area=1075,
            )
        ]

    def cancel(self) -> None:
        pass


def test_initial_split_does_not_use_generative_layering_by_default() -> None:
    assert AnalysisOptions().use_layered is False


def test_initial_split_defaults_to_quick_candidate_mode() -> None:
    assert AppSettings().analysis_candidate_mode == "quick"
    assert AnalysisOptions().candidate_mode == "quick"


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
    assert result.candidate_mode == "quick"
    assert any(layer.text and layer.text.content == "PLAY" for layer in store.manifest.layers)
    assert (store.root / "project.json").exists()


def test_segmented_candidates_are_deduplicated_by_mask() -> None:
    first = ComponentProposal("first", LayerKind.ICON, Bounds(x=8, y=8, width=30, height=30))
    second = ComponentProposal("second", LayerKind.ICON, Bounds(x=9, y=9, width=30, height=30))
    first_mask = Image.new("L", (64, 64), 0)
    second_mask = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(first_mask).ellipse((8, 8, 37, 37), fill=255)
    ImageDraw.Draw(second_mask).ellipse((8, 8, 37, 37), fill=255)

    proposals, masks = AnalysisPipeline._deduplicate_segmented(
        [first, second],
        [first_mask, second_mask],
        16,
    )

    assert proposals == [first]
    assert masks == [first_mask]


def test_exhaustive_mode_uses_sam2_masks_directly(tmp_path: Path) -> None:
    source = make_ui(tmp_path / "input.png")
    store = ProjectStore.create(tmp_path / "sam2.uisep", source)
    model = tmp_path / "models" / "checkpoints" / "sam2.1-hiera-large" / "model.safetensors"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"sam2")
    settings = AppSettings(
        comfy_root=str(tmp_path / "comfy"),
        model_root=str(tmp_path / "models"),
        auto_start_comfy=False,
    )
    pipeline = AnalysisPipeline(settings, sam2=StubSam2())
    try:
        result = pipeline.run(
            store,
            options=AnalysisOptions(
                candidate_mode="exhaustive",
                use_ocr=False,
                use_vlm=False,
                use_layered=False,
                use_sam=False,
                use_birefnet=False,
                max_components=16,
            ),
        )
    finally:
        pipeline.close()

    created = [store.manifest.layer(layer_id) for layer_id in result.created_layer_ids]
    assert "SAM 2.1 Hiera Large Automatic Mask Generator" in result.used_models
    assert len(created) == 1
    assert created[0].bounds == Bounds(x=28, y=34, width=37, height=37)
    assert created[0].confidence.mask == 0.94


def test_manual_layer_recognition_falls_back_to_visible_text(tmp_path: Path) -> None:
    source = make_ui(tmp_path / "input.png")
    store = ProjectStore.create(tmp_path / "recognize.uisep", source)
    mask = Image.new("L", (store.manifest.canvas.width, store.manifest.canvas.height), 0)
    ImageDraw.Draw(mask).rectangle((60, 78, 128, 108), fill=255)
    layer = store.add_layer_from_mask(mask, "手动套索", LayerKind.UNKNOWN)
    settings = AppSettings(
        comfy_root=str(tmp_path / "missing-comfy"),
        model_root=str(tmp_path / "models"),
        auto_start_comfy=False,
    )
    pipeline = AnalysisPipeline(settings, ocr=StubOCR())
    try:
        result = pipeline.recognize_layer(store, layer.id)
    finally:
        pipeline.close()

    assert result.name == "PLAY"
    assert result.kind == LayerKind.TEXT
    assert result.confidence == 0.95


def test_manual_layer_recognition_uses_english_fallback_for_non_ascii_text(tmp_path: Path) -> None:
    source = make_ui(tmp_path / "input.png")
    store = ProjectStore.create(tmp_path / "recognize-english.uisep", source)
    mask = Image.new("L", (store.manifest.canvas.width, store.manifest.canvas.height), 0)
    ImageDraw.Draw(mask).rectangle((60, 78, 128, 108), fill=255)
    layer = store.add_layer_from_mask(mask, "手动套索", LayerKind.UNKNOWN)
    settings = AppSettings(
        comfy_root=str(tmp_path / "missing-comfy"),
        model_root=str(tmp_path / "models"),
        auto_start_comfy=False,
    )
    pipeline = AnalysisPipeline(settings, ocr=StubChineseOCR())
    try:
        result = pipeline.recognize_layer(store, layer.id)
    finally:
        pipeline.close()

    assert result.name == "Text"
    assert result.kind == LayerKind.TEXT


def test_manual_mask_refinement_reuses_soft_alpha_fusion(tmp_path: Path, monkeypatch) -> None:
    source = make_ui(tmp_path / "input.png")
    store = ProjectStore.create(tmp_path / "soft-alpha.uisep", source)
    size = (store.manifest.canvas.width, store.manifest.canvas.height)
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rectangle((48, 68, 138, 116), fill=255)
    layer = store.add_layer_from_mask(mask, "manual", LayerKind.CONTROL)
    settings = AppSettings(
        comfy_root=str(tmp_path / "missing-comfy"),
        model_root=str(tmp_path / "models"),
        auto_start_comfy=False,
    )
    pipeline = AnalysisPipeline(settings)
    foreground_prior = Image.linear_gradient("L").resize(size)
    monkeypatch.setattr(pipeline, "_run_birefnet", lambda *_args, **_kwargs: foreground_prior)
    try:
        refined = pipeline.refine_layer_mask(store, layer.id, bounds=layer.bounds)
    finally:
        pipeline.close()

    assert sum(refined.histogram()[1:255]) > 0
