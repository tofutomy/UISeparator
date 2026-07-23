from pathlib import Path

from PIL import Image, ImageDraw
from PySide6.QtGui import QUndoStack

from tests.helpers import make_ui
from uisep.domain.models import LayerKind
from uisep.domain.project import ProjectStore
from uisep.ui.commands import LayerBatchPresenceCommand


def test_analysis_layers_undo_as_one_batch_refresh(qtbot, tmp_path: Path) -> None:
    source = make_ui(tmp_path / "input.png")
    store = ProjectStore.create(tmp_path / "batch.uisep", source)
    mask = Image.new("L", (store.manifest.canvas.width, store.manifest.canvas.height), 0)
    ImageDraw.Draw(mask).rectangle((10, 10, 80, 80), fill=255)
    layers = [
        store.add_layer_from_mask(mask, f"layer-{index}", LayerKind.ICON)
        for index in range(3)
    ]
    refreshes: list[bool] = []
    stack = QUndoStack()
    command = LayerBatchPresenceCommand(
        store,
        layers,
        lambda: refreshes.append(True),
        already_applied=True,
        text="analysis",
    )

    stack.push(command)
    assert refreshes == []
    stack.undo()
    assert refreshes == [True]
    assert all(layer.id not in {item.id for item in store.manifest.layers} for layer in layers)
    stack.redo()
    assert refreshes == [True, True]
    assert all(layer.id in {item.id for item in store.manifest.layers} for layer in layers)
