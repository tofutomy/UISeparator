from pathlib import Path

from PIL import Image, ImageDraw

from tests.helpers import make_ui
from uisep.domain.models import Bounds, LayerKind
from uisep.domain.project import ProjectStore


def test_project_roundtrip_and_assets(tmp_path: Path) -> None:
    source = make_ui(tmp_path / "source.png")
    store = ProjectStore.create(tmp_path / "sample.uisep", source)
    mask = Image.new("L", (192, 128), 0)
    ImageDraw.Draw(mask).ellipse((28, 34, 64, 70), fill=255)
    layer = store.add_layer_from_mask(mask, "icon", LayerKind.ICON)
    text = store.add_text_layer("开始", Bounds(x=70, y=82, width=54, height=22), 0.92, language="zh")
    store.save()

    loaded = ProjectStore.load(store.root)
    assert loaded.manifest.canvas.width == 192
    assert loaded.manifest.canvas.color_space == "sRGB"
    assert loaded.absolute(layer.rgba_asset).exists()
    assert loaded.absolute(layer.mask_asset).exists()
    assert loaded.manifest.layer(text.id).text.content == "开始"
    assert loaded.manifest.schema_version == 1


def test_project_rejects_asset_escape(tmp_path: Path) -> None:
    store = ProjectStore.create(tmp_path / "safe.uisep", make_ui(tmp_path / "source.png"))
    try:
        store.absolute("../../outside.png")
    except ValueError:
        pass
    else:
        raise AssertionError("asset escape was accepted")
