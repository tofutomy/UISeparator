import json
from pathlib import Path

from PIL import Image, ImageDraw
from psd_tools import PSDImage

from tests.helpers import make_ui
from uisep.domain.models import Bounds, LayerKind
from uisep.domain.project import ProjectStore
from uisep.exporting.exporter import ProjectExporter


def test_export_contract_and_readable_psd(tmp_path: Path) -> None:
    source = make_ui(tmp_path / "source.png")
    store = ProjectStore.create(tmp_path / "game.uisep", source)
    mask = Image.new("L", (192, 128), 0)
    ImageDraw.Draw(mask).ellipse((28, 34, 64, 70), fill=255)
    store.add_layer_from_mask(mask, "头像", LayerKind.ICON)
    store.add_text_layer("开始", Bounds(x=70, y=82, width=54, height=22), 0.95, language="zh")
    store.save()
    destination = tmp_path / "export"
    result = ProjectExporter().export(store, destination)
    assert (destination / "ui.psd").exists()
    assert (destination / "preview.png").exists()
    assert (destination / "ui-layout.json").exists()
    assert (destination / "report.json").exists()
    assert (destination / "assets").is_dir()
    layout = json.loads((destination / "ui-layout.json").read_text(encoding="utf-8"))
    report = json.loads((destination / "report.json").read_text(encoding="utf-8"))
    assert layout["schemaVersion"] == 1
    assert report["psdBackend"] in {"PhotoshopAPI", "psd-tools"}
    psd = PSDImage.open(destination / "ui.psd")
    assert psd.size == (192, 128)
    assert len(list(psd)) >= 2
    if result.psd_backend == "PhotoshopAPI":
        kinds = {layer.kind for layer in psd}
        assert "type" in kinds
        icon = next(layer for layer in psd if layer.name.rstrip("\x00") == "头像")
        assert abs(icon.left - 28) <= 1
        assert abs(icon.top - 34) <= 1
    assert result.assets
