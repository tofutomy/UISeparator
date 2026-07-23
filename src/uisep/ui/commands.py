from __future__ import annotations

from collections.abc import Callable
from io import BytesIO

from PIL import Image
from PySide6.QtGui import QUndoCommand

from uisep.domain.models import LayerNode
from uisep.domain.project import ProjectStore


def _png_bytes(image: Image.Image) -> bytes:
    stream = BytesIO()
    image.convert("L").save(stream, format="PNG")
    return stream.getvalue()


class MaskEditCommand(QUndoCommand):
    def __init__(
        self,
        store: ProjectStore,
        layer_id: str,
        before: Image.Image,
        after: Image.Image,
        refresh: Callable[[], None],
        text: str = "编辑掩码",
    ) -> None:
        super().__init__(text)
        self.store = store
        self.layer_id = layer_id
        self.before = _png_bytes(before)
        self.after = _png_bytes(after)
        self.refresh = refresh

    def _apply(self, data: bytes) -> None:
        with Image.open(BytesIO(data)) as opened:
            self.store.replace_layer_mask(self.layer_id, opened.convert("L"))
        self.refresh()

    def undo(self) -> None:
        self._apply(self.before)

    def redo(self) -> None:
        self._apply(self.after)


class LayerStateCommand(QUndoCommand):
    def __init__(
        self,
        store: ProjectStore,
        layer_id: str,
        before: LayerNode,
        after: LayerNode,
        refresh: Callable[[], None],
        text: str = "修改图层",
    ) -> None:
        super().__init__(text)
        self.store = store
        self.layer_id = layer_id
        self.before = before.model_dump(mode="json")
        self.after = after.model_dump(mode="json")
        self.refresh = refresh

    def _apply(self, state: dict[str, object]) -> None:
        index = next(i for i, layer in enumerate(self.store.manifest.layers) if layer.id == self.layer_id)
        self.store.manifest.layers[index] = LayerNode.model_validate(state)
        self.store.mark_dirty()
        self.refresh()

    def undo(self) -> None:
        self._apply(self.before)

    def redo(self) -> None:
        self._apply(self.after)


class LayerPresenceCommand(QUndoCommand):
    """Add or remove a layer without deleting its recoverable asset files."""

    def __init__(
        self,
        store: ProjectStore,
        layer: LayerNode,
        refresh: Callable[[], None],
        *,
        present_on_redo: bool,
        text: str,
    ) -> None:
        super().__init__(text)
        self.store = store
        self.state = layer.model_dump(mode="json")
        self.layer_id = layer.id
        self.index = next(
            (index for index, item in enumerate(store.manifest.layers) if item.id == layer.id),
            len(store.manifest.layers),
        )
        self.refresh = refresh
        self.present_on_redo = present_on_redo

    def _set_present(self, present: bool) -> None:
        current = next((item for item in self.store.manifest.layers if item.id == self.layer_id), None)
        if present and current is None:
            self.store.manifest.layers.insert(
                min(self.index, len(self.store.manifest.layers)), LayerNode.model_validate(self.state)
            )
        elif not present and current is not None:
            for child in self.store.manifest.layers:
                if child.parent_id == self.layer_id:
                    child.parent_id = current.parent_id
            self.store.manifest.layers.remove(current)
        self.store.mark_dirty()
        self.refresh()

    def undo(self) -> None:
        self._set_present(not self.present_on_redo)

    def redo(self) -> None:
        self._set_present(self.present_on_redo)


class LayerBatchPresenceCommand(QUndoCommand):
    """Undo or redo a completed analysis as one UI refresh."""

    def __init__(
        self,
        store: ProjectStore,
        layers: list[LayerNode],
        refresh: Callable[[], None],
        *,
        already_applied: bool = False,
        text: str = "批量修改图层",
    ) -> None:
        super().__init__(text)
        self.store = store
        self.states = [layer.model_dump(mode="json") for layer in layers]
        self.layer_ids = {layer.id for layer in layers}
        self.indices = {
            layer.id: next(
                (index for index, item in enumerate(store.manifest.layers) if item.id == layer.id),
                len(store.manifest.layers),
            )
            for layer in layers
        }
        self.refresh = refresh
        self._skip_first_redo = already_applied

    def _set_present(self, present: bool) -> None:
        existing = {layer.id for layer in self.store.manifest.layers}
        if present:
            entries = sorted(
                ((self.indices[str(state["id"])], state) for state in self.states),
                key=lambda entry: entry[0],
            )
            for index, state in entries:
                layer_id = str(state["id"])
                if layer_id in existing:
                    continue
                self.store.manifest.layers.insert(
                    min(index, len(self.store.manifest.layers)), LayerNode.model_validate(state)
                )
                existing.add(layer_id)
        else:
            parent_by_id = {
                str(state["id"]): state.get("parent_id")
                for state in self.states
            }
            for layer in self.store.manifest.layers:
                if layer.id in self.layer_ids:
                    continue
                parent = layer.parent_id
                while parent in self.layer_ids:
                    parent = parent_by_id.get(parent)
                layer.parent_id = parent
            self.store.manifest.layers[:] = [
                layer for layer in self.store.manifest.layers if layer.id not in self.layer_ids
            ]
        self.store.mark_dirty()
        self.refresh()

    def undo(self) -> None:
        self._set_present(False)

    def redo(self) -> None:
        if self._skip_first_redo:
            self._skip_first_redo = False
            return
        self._set_present(True)
