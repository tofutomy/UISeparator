from PIL import Image, ImageChops, ImageDraw
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

from tests.helpers import make_ui
from uisep.config import SettingsStore
from uisep.domain.models import Bounds, LayerKind
from uisep.domain.project import ProjectStore
from uisep.services.analysis import LayerRecognitionResult
from uisep.ui.canvas import _make_selection_outline
from uisep.ui.main_window import MainWindow
from uisep.ui.mask_refine_dialog import MaskRefineDialog


def test_main_window_starts_without_external_llama_path(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    assert window.windowTitle() == "UI Separator"
    assert not hasattr(window.settings, "llama_server_path")
    assert "runtime" in str(window.llama_runtime.root).lower()
    assert window.analysis_mode_combo.currentData() in {"quick", "exhaustive", "hybrid"}


def test_analysis_candidate_mode_is_persisted_from_toolbar(qtbot, tmp_path) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.settings_store = SettingsStore(tmp_path / "settings.json")
    window.analysis_mode_combo.setCurrentIndex(window.analysis_mode_combo.findData("quick"))
    index = window.analysis_mode_combo.findData("exhaustive")

    window.analysis_mode_combo.setCurrentIndex(index)

    assert window.settings.analysis_candidate_mode == "exhaustive"
    assert window.settings_store.load().analysis_candidate_mode == "exhaustive"


def test_toolbar_groups_view_overlay_and_processing_shortcuts(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)

    assert set(window.element_overlay_actions) == {"off", "checked", "all"}
    assert window.element_overlay_group.isExclusive()
    assert window.element_overlay_actions["off"].isChecked()
    assert set(window.view_mode_actions) == {"original", "selected", "composite", "heatmap"}
    assert window.view_mode_group.isExclusive()
    assert window.view_mode_actions["original"].isChecked()
    assert window.sam_action in window.mask_toolbar.actions()
    assert window.refine_action in window.mask_toolbar.actions()
    assert window.background_action in window.view_toolbar.actions()
    assert window.element_action in window.view_toolbar.actions()
    assert window.export_layer_png_action.text() == "导出选中图层 PNG…"
    assert window.export_layer_png_button.text() == "导出选中图层 PNG…"


def test_export_selected_layers_png_exports_every_selected_layer(
    qtbot, monkeypatch, tmp_path
) -> None:
    store = ProjectStore.create(tmp_path / "batch-export.uisep", make_ui(tmp_path / "input.png"))
    size = (store.manifest.canvas.width, store.manifest.canvas.height)
    first_mask = Image.new("L", size, 0)
    second_mask = Image.new("L", size, 0)
    ImageDraw.Draw(first_mask).rectangle((12, 12, 40, 40), fill=255)
    ImageDraw.Draw(second_mask).rectangle((112, 64, 150, 100), fill=255)
    first = store.add_layer_from_mask(first_mask, "Selected Layer", LayerKind.ICON)
    second = store.add_layer_from_mask(second_mask, "Selected Layer", LayerKind.CONTROL)
    destination = tmp_path / "exported"
    destination.mkdir()
    window = MainWindow()
    qtbot.addWidget(window)
    window.set_project(store)
    first_item = window._find_layer_item(first.id)
    second_item = window._find_layer_item(second.id)
    assert first_item is not None
    assert second_item is not None
    window.layer_tree.clearSelection()
    first_item.setSelected(True)
    second_item.setSelected(True)
    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        lambda _parent, _title, _initial: str(destination),
    )

    window.export_selected_layer_png()

    assert (destination / "Selected_Layer.png").is_file()
    assert (destination / "Selected_Layer-2.png").is_file()
    assert "已导出 2 个选中图层 PNG" in window.status_label.text()


def test_mask_refine_dialog_exposes_alpha_cutoff_slider(qtbot) -> None:
    dialog = MaskRefineDialog()
    qtbot.addWidget(dialog)
    emitted: list[tuple[int, float, float]] = []
    dialog.values_changed.connect(
        lambda expand, feather, alpha_cutoff: emitted.append((expand, feather, alpha_cutoff))
    )

    dialog.expand_slider.setValue(-12)
    dialog.feather_slider.setValue(35)
    dialog.alpha_cutoff_slider.setValue(50)

    assert dialog.values() == (-12, 3.5, 0.5)
    assert dialog.expand_value.text() == "-12 px"
    assert dialog.feather_value.text() == "3.5 px"
    assert dialog.alpha_cutoff_value.text() == "50%"
    assert emitted[-1] == (-12, 3.5, 0.5)


def test_mask_refine_dialog_samples_colour_and_switches_region_mode(qtbot) -> None:
    source = Image.new("RGB", (12, 4), (20, 40, 200))
    ImageDraw.Draw(source).rectangle((0, 0, 3, 3), fill=(210, 30, 40))
    mask = Image.new("L", source.size, 255)
    dialog = MaskRefineDialog(source=source, mask=mask)
    qtbot.addWidget(dialog)
    emitted: list[tuple[tuple[int, int] | None, int, bool]] = []
    dialog.color_settings_changed.connect(lambda: emitted.append(dialog.color_values()))

    dialog.set_color_sample((1, 1))
    dialog.color_tolerance_slider.setValue(36)
    dialog.color_mode_combo.setCurrentIndex(1)
    dialog.actual_size_button.click()
    dialog.zoom_in_button.click()

    assert dialog.color_values() == ((1, 1), 36, False)
    assert dialog.sample_color_value.text() == "RGB 210, 30, 40"
    assert dialog.clear_sample_button.isEnabled()
    assert emitted[-1] == ((1, 1), 36, False)
    assert dialog.sample_preview.zoom_factor == 1.25
    dialog.actual_size_button.click()
    assert dialog.sample_preview.zoom_factor == 1.0


def test_mask_refine_dialog_focuses_mask_content_and_pans_with_middle_drag_signal(qtbot) -> None:
    source = Image.new("RGB", (400, 200), (30, 45, 70))
    mask = Image.new("L", source.size, 0)
    ImageDraw.Draw(mask).rectangle((330, 70, 390, 130), fill=255)
    dialog = MaskRefineDialog(source=source, mask=mask)
    qtbot.addWidget(dialog)
    dialog.show()

    qtbot.waitUntil(
        lambda: dialog.sample_scroll.horizontalScrollBar().value() > 0,
        timeout=2000,
    )

    assert dialog.sample_preview.zoom_factor > 1.0
    before = dialog.sample_scroll.horizontalScrollBar().value()
    dialog.sample_preview.pan_requested.emit(40, 0)
    assert dialog.sample_scroll.horizontalScrollBar().value() < before
    dialog.focus_preview_button.click()
    qtbot.waitUntil(lambda: dialog.sample_scroll.horizontalScrollBar().value() > 0)


def test_mask_refine_preview_commits_as_one_undoable_edit(
    qtbot, monkeypatch, tmp_path
) -> None:
    store = ProjectStore.create(tmp_path / "refine.uisep", make_ui(tmp_path / "input.png"))
    mask = Image.new("L", (store.manifest.canvas.width, store.manifest.canvas.height), 0)
    ImageDraw.Draw(mask).rectangle((30, 30, 80, 80), fill=255)
    layer = store.add_layer_from_mask(mask, "refine", LayerKind.ICON)
    window = MainWindow()
    qtbot.addWidget(window)
    window.set_project(store)
    window._select_layer_id(layer.id)
    before = window._layer_mask(layer)
    preview_visible = False

    def adjust_and_accept(dialog: MaskRefineDialog) -> QDialog.DialogCode:
        nonlocal preview_visible
        dialog.expand_slider.setValue(4)
        dialog.feather_slider.setValue(20)
        dialog.alpha_cutoff_slider.setValue(50)
        preview_visible = not window.canvas._mask_pixmap.isNull()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(MaskRefineDialog, "exec", adjust_and_accept)

    window.refine_selected_mask()

    after = window._layer_mask(layer)
    assert preview_visible
    assert ImageChops.difference(before, after).getbbox() is not None
    assert window.undo_stack.count() == 1
    window.undo_stack.undo()
    assert ImageChops.difference(before, window._layer_mask(layer)).getbbox() is None


def test_colour_crop_previews_and_commits_connected_region(qtbot, monkeypatch, tmp_path) -> None:
    source = Image.new("RGB", (12, 4), (20, 40, 200))
    draw = ImageDraw.Draw(source)
    draw.rectangle((0, 0, 3, 3), fill=(210, 30, 40))
    draw.rectangle((8, 0, 11, 3), fill=(214, 34, 44))
    source_path = tmp_path / "input.png"
    source.save(source_path)
    store = ProjectStore.create(tmp_path / "colour-cut.uisep", source_path)
    mask = Image.new("L", source.size, 255)
    layer = store.add_layer_from_mask(mask, "colour", LayerKind.ICON)
    window = MainWindow()
    qtbot.addWidget(window)
    window.set_project(store)
    window._select_layer_id(layer.id)
    preview_pixels: list[tuple[int, int]] = []

    def sample_and_accept(dialog: MaskRefineDialog) -> QDialog.DialogCode:
        dialog.color_tolerance_slider.setValue(12)
        dialog.set_color_sample((1, 1))
        preview = window.canvas._mask_pixmap.toImage()
        preview_pixels.append(
            (
                preview.pixelColor(1, 1).alpha(),
                preview.pixelColor(9, 1).alpha(),
            )
        )
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(MaskRefineDialog, "exec", sample_and_accept)

    window.refine_selected_mask()

    after = window._layer_mask(layer)
    assert preview_pixels[0][0] == 0
    assert preview_pixels[0][1] > 0
    assert after.getpixel((1, 1)) == 0
    assert after.getpixel((9, 1)) == 255
    window.undo_stack.undo()
    assert window._layer_mask(layer).getpixel((9, 1)) == 255


def test_cancelled_mask_refine_only_discards_preview(qtbot, monkeypatch, tmp_path) -> None:
    store = ProjectStore.create(tmp_path / "cancel-refine.uisep", make_ui(tmp_path / "input.png"))
    mask = Image.new("L", (store.manifest.canvas.width, store.manifest.canvas.height), 0)
    ImageDraw.Draw(mask).rectangle((30, 30, 80, 80), fill=255)
    layer = store.add_layer_from_mask(mask, "refine", LayerKind.ICON)
    window = MainWindow()
    qtbot.addWidget(window)
    window.set_project(store)
    window._select_layer_id(layer.id)
    before = window._layer_mask(layer)

    def adjust_and_cancel(dialog: MaskRefineDialog) -> QDialog.DialogCode:
        dialog.expand_slider.setValue(8)
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(MaskRefineDialog, "exec", adjust_and_cancel)

    window.refine_selected_mask()

    assert ImageChops.difference(before, window._layer_mask(layer)).getbbox() is None
    assert window.undo_stack.count() == 0


def test_failed_worker_is_released_only_after_thread_stops(qtbot, monkeypatch, tmp_path) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr("uisep.ui.main_window.app_data_root", lambda: tmp_path)
    monkeypatch.setattr(QMessageBox, "exec", lambda _self: QMessageBox.StandardButton.Ok)

    def fail(_progress, _cancel):
        raise RuntimeError("expected failure")

    window._start_task("失败测试", fail, lambda _result: None)
    qtbot.waitUntil(lambda: (tmp_path / "logs" / "task-errors.log").exists(), timeout=5000)
    assert window._thread is None
    assert window._worker is None
    assert "expected failure" in (tmp_path / "logs" / "task-errors.log").read_text(encoding="utf-8")


def test_success_callback_runs_after_worker_thread_is_gone(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    delivered = []

    def finished(result):
        delivered.append((result, window._thread, window._busy))

    window._start_task("成功测试", lambda _progress, _cancel: "done", finished)
    qtbot.waitUntil(lambda: bool(delivered), timeout=5000)
    assert delivered == [("done", None, False)]


def test_new_lasso_layer_is_recognized_and_named(qtbot, monkeypatch, tmp_path) -> None:
    store = ProjectStore.create(tmp_path / "lasso.uisep", make_ui(tmp_path / "input.png"))
    window = MainWindow()
    qtbot.addWidget(window)
    window.set_project(store)
    window.layer_tree.clearSelection()

    def recognize(_self, _store, _layer_id, **_kwargs):
        return LayerRecognitionResult("Start Button", LayerKind.CONTROL, 0.91, "测试识别器")

    monkeypatch.setattr("uisep.ui.main_window.AnalysisPipeline.recognize_layer", recognize)

    window._lasso_selected([(54, 76), (132, 76), (132, 112), (54, 112)])

    qtbot.waitUntil(
        lambda: any(layer.name == "Start Button" for layer in store.manifest.layers),
        timeout=5000,
    )
    created = next(layer for layer in store.manifest.layers if layer.name == "Start Button")
    assert created.kind == LayerKind.CONTROL
    assert created.confidence.semantic == 0.91
    assert "自动识别命名：测试识别器" in created.notes
    assert window.undo_stack.count() == 2


def test_layer_visibility_toggle_defers_tree_rebuild(qtbot, tmp_path) -> None:
    source = make_ui(tmp_path / "input.png")
    store = ProjectStore.create(tmp_path / "toggle.uisep", source)
    mask = Image.new("L", (store.manifest.canvas.width, store.manifest.canvas.height), 0)
    ImageDraw.Draw(mask).rectangle((20, 20, 100, 100), fill=255)
    layer = store.add_layer_from_mask(mask, "toggle", LayerKind.ICON)
    window = MainWindow()
    qtbot.addWidget(window)
    window.set_project(store)

    item = window.layer_tree.topLevelItem(1)
    assert item.data(0, Qt.ItemDataRole.UserRole) == layer.id
    item.setCheckState(0, Qt.CheckState.Unchecked)
    assert item.data(0, Qt.ItemDataRole.UserRole) == layer.id
    qtbot.waitUntil(lambda: not store.manifest.layer(layer.id).visible, timeout=2000)
    qtbot.wait(50)
    assert window.layer_tree.topLevelItemCount() == 2


def test_stale_tree_selection_is_ignored_after_layer_removal(qtbot, tmp_path) -> None:
    store = ProjectStore.create(tmp_path / "stale.uisep", make_ui(tmp_path / "input.png"))
    mask = Image.new("L", (store.manifest.canvas.width, store.manifest.canvas.height), 0)
    ImageDraw.Draw(mask).rectangle((20, 20, 80, 80), fill=255)
    layer = store.add_layer_from_mask(mask, "removed", LayerKind.ICON)
    window = MainWindow()
    qtbot.addWidget(window)
    window.set_project(store)
    window._select_layer_id(layer.id)
    assert window.selected_layer() is not None

    store.manifest.layers.remove(layer)
    window.refresh_all()

    assert window.selected_layers() == []
    assert window.layer_tree.topLevelItemCount() == 1


def test_prompt_points_can_be_removed_or_cleared(qtbot, tmp_path) -> None:
    store = ProjectStore.create(tmp_path / "prompts.uisep", make_ui(tmp_path / "input.png"))
    window = MainWindow()
    qtbot.addWidget(window)
    window.set_project(store)
    window.show()
    qtbot.wait(50)

    window.canvas.set_tool("positive")
    positive_position = window.canvas.mapFromScene(QPointF(40, 40))
    qtbot.mouseClick(window.canvas.viewport(), Qt.MouseButton.LeftButton, pos=positive_position)
    window.canvas.set_tool("negative")
    negative_position = window.canvas.mapFromScene(QPointF(110, 70))
    qtbot.mouseClick(window.canvas.viewport(), Qt.MouseButton.LeftButton, pos=negative_position)
    assert window._positive_points == [(40, 40)]
    assert window._negative_points == [(110, 70)]

    qtbot.mouseClick(window.canvas.viewport(), Qt.MouseButton.RightButton, pos=positive_position)
    assert window._positive_points == []
    assert window._negative_points == [(110, 70)]
    assert "已删除一个正点" in window.status_label.text()

    window.clear_prompts_action.trigger()
    assert window._positive_points == []
    assert window._negative_points == []
    assert window.canvas._points == []
    assert window.status_label.text() == "已清空全部 SAM 提示"


def test_open_project_remembers_last_directory(qtbot, monkeypatch, tmp_path) -> None:
    projects = tmp_path / "projects"
    projects.mkdir()
    store = ProjectStore.create(projects / "remember.uisep", make_ui(tmp_path / "input.png"))
    previous = tmp_path / "previous"
    previous.mkdir()
    window = MainWindow()
    qtbot.addWidget(window)
    window.settings_store = SettingsStore(tmp_path / "settings.json")
    window.settings.last_project_directory = str(previous)
    captured: dict[str, str] = {}

    def choose_folder(_parent, _title, initial) -> str:
        captured["initial"] = initial
        return str(store.root)

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", choose_folder)

    window.open_project()

    assert captured["initial"] == str(previous)
    assert window.store is not None and window.store.root == store.root
    assert window.settings_store.load().last_project_directory == str(projects.resolve())


def test_coloured_element_overlay_toggles_multiselection(qtbot, tmp_path) -> None:
    source = make_ui(tmp_path / "input.png")
    store = ProjectStore.create(tmp_path / "overlay.uisep", source)
    first_mask = Image.new("L", (store.manifest.canvas.width, store.manifest.canvas.height), 0)
    second_mask = Image.new("L", first_mask.size, 0)
    hidden_mask = Image.new("L", first_mask.size, 0)
    ImageDraw.Draw(first_mask).rectangle((12, 12, 52, 52), fill=255)
    ImageDraw.Draw(second_mask).rectangle((112, 64, 160, 108), fill=255)
    ImageDraw.Draw(hidden_mask).rectangle((166, 88, 186, 118), fill=255)
    first = store.add_layer_from_mask(first_mask, "first", LayerKind.ICON)
    second = store.add_layer_from_mask(second_mask, "second", LayerKind.CONTROL)
    text = store.add_text_layer("text", Bounds(x=64, y=14, width=30, height=22), 0.9)
    hidden = store.add_layer_from_mask(hidden_mask, "hidden", LayerKind.DECORATION)
    hidden.visible = False
    window = MainWindow()
    qtbot.addWidget(window)
    window.set_project(store)

    window.element_overlay_actions["checked"].trigger()

    assert window._element_overlay_mode == "checked"
    assert window.element_overlay_actions["checked"].isChecked()
    assert window.canvas.element_overlay_visible
    assert window._element_overlay_image is not None
    assert window._element_overlay_image.getpixel((174, 96))[3] == 0
    assert window._element_overlay_image.getpixel((20, 20))[:3] != window._element_overlay_image.getpixel(
        (120, 72)
    )[:3]

    window.canvas.elementClicked.emit(20, 20)
    qtbot.waitUntil(lambda: {layer.id for layer in window.selected_layers()} == {first.id})
    window.canvas.elementClicked.emit(120, 72)
    qtbot.waitUntil(
        lambda: {layer.id for layer in window.selected_layers()} == {first.id, second.id}
    )
    window.canvas.elementClicked.emit(20, 20)
    qtbot.waitUntil(lambda: {layer.id for layer in window.selected_layers()} == {second.id})
    window.canvas.elementClicked.emit(72, 20)
    qtbot.waitUntil(lambda: {layer.id for layer in window.selected_layers()} == {second.id, text.id})
    window.canvas.elementClicked.emit(72, 20)
    qtbot.waitUntil(lambda: {layer.id for layer in window.selected_layers()} == {second.id})

    window.element_overlay_actions["all"].trigger()
    assert window._element_overlay_mode == "all"
    assert window.element_overlay_actions["all"].isChecked()
    assert window.canvas.element_overlay_visible
    assert window._element_overlay_image.getpixel((174, 96))[3] > 0
    window.canvas.elementClicked.emit(174, 96)
    qtbot.waitUntil(
        lambda: {layer.id for layer in window.selected_layers()} == {second.id, hidden.id}
    )

    window.element_overlay_actions["off"].trigger()
    assert window._element_overlay_mode == "off"
    assert window.element_overlay_actions["off"].isChecked()
    assert not window.canvas.element_overlay_visible


def test_selected_element_outline_is_two_tone_and_outside_mask() -> None:
    mask = Image.new("L", (40, 40), 0)
    ImageDraw.Draw(mask).rectangle((10, 10, 24, 24), fill=255)

    outline = _make_selection_outline(mask, QColor(255, 226, 66))

    assert outline.getpixel((16, 16))[3] == 0
    assert outline.getpixel((8, 16))[:3] == (255, 226, 66)
    assert outline.getpixel((5, 16))[:3] == (18, 20, 28)
    assert outline.getpixel((4, 16))[3] == 0


def test_overlay_selection_can_merge_with_one_refresh(qtbot, tmp_path) -> None:
    source = make_ui(tmp_path / "input.png")
    store = ProjectStore.create(tmp_path / "merge-overlay.uisep", source)
    first_mask = Image.new("L", (store.manifest.canvas.width, store.manifest.canvas.height), 0)
    ImageDraw.Draw(first_mask).rectangle((10, 10, 44, 44), fill=255)
    first = store.add_layer_from_mask(first_mask, "first", LayerKind.ICON)
    second = store.add_text_layer("second", Bounds(x=80, y=50, width=43, height=43), 0.95)
    window = MainWindow()
    qtbot.addWidget(window)
    window.set_project(store)
    window.element_overlay_actions["checked"].trigger()
    window.canvas.elementClicked.emit(20, 20)
    window.canvas.elementClicked.emit(90, 60)
    qtbot.waitUntil(lambda: len(window.selected_layers()) == 2)

    window.merge_selected()

    qtbot.waitUntil(lambda: len(store.manifest.layers) == 4)
    qtbot.waitUntil(lambda: len(window.selected_layers()) == 1)
    assert not store.manifest.layer(first.id).visible
    assert not store.manifest.layer(second.id).visible
    assert window.selected_layer().name == "first + second"


def test_selected_layer_view_hides_selection_visuals(qtbot, tmp_path) -> None:
    source = make_ui(tmp_path / "input.png")
    store = ProjectStore.create(tmp_path / "selected-view.uisep", source)
    mask = Image.new("L", (store.manifest.canvas.width, store.manifest.canvas.height), 0)
    ImageDraw.Draw(mask).rectangle((20, 20, 80, 80), fill=255)
    layer = store.add_layer_from_mask(mask, "selected", LayerKind.ICON)
    window = MainWindow()
    qtbot.addWidget(window)
    window.set_project(store)
    window._select_layer_id(layer.id)
    window._set_element_overlay_mode("all")

    window.view_mode_actions["selected"].trigger()

    assert window._view_mode == "selected"
    assert window.view_mode_actions["selected"].isChecked()
    assert not window.canvas.element_overlay_visible
    assert window.canvas._mask_pixmap.isNull()


def test_selected_layer_view_composites_all_selected_layers(qtbot, tmp_path) -> None:
    source = make_ui(tmp_path / "input.png")
    store = ProjectStore.create(tmp_path / "selected-multiple.uisep", source)
    size = (store.manifest.canvas.width, store.manifest.canvas.height)
    first_mask = Image.new("L", size, 0)
    second_mask = Image.new("L", size, 0)
    ImageDraw.Draw(first_mask).rectangle((12, 12, 52, 52), fill=255)
    ImageDraw.Draw(second_mask).rectangle((112, 64, 160, 108), fill=255)
    first = store.add_layer_from_mask(first_mask, "first", LayerKind.ICON)
    second = store.add_layer_from_mask(second_mask, "second", LayerKind.CONTROL)
    second.visible = False
    window = MainWindow()
    qtbot.addWidget(window)
    window.set_project(store)
    first_item = window._find_layer_item(first.id)
    second_item = window._find_layer_item(second.id)
    assert first_item is not None
    assert second_item is not None
    window.layer_tree.clearSelection()
    first_item.setSelected(True)
    second_item.setSelected(True)

    window._set_view_mode("selected")

    rendered = window.canvas._base_pixmap.toImage()
    assert rendered.pixelColor(20, 20).alpha() > 0
    assert rendered.pixelColor(120, 72).alpha() > 0
    assert rendered.pixelColor(5, 120).alpha() == 0


def test_brush_eraser_size_preview_outline_and_persistence(qtbot, tmp_path) -> None:
    store = ProjectStore.create(tmp_path / "brush.uisep", make_ui(tmp_path / "input.png"))
    mask = Image.new("L", (store.manifest.canvas.width, store.manifest.canvas.height), 0)
    ImageDraw.Draw(mask).rectangle((20, 20, 100, 100), fill=255)
    layer = store.add_layer_from_mask(mask, "editable", LayerKind.ICON)
    window = MainWindow()
    qtbot.addWidget(window)
    window.settings_store = SettingsStore(tmp_path / "settings.json")
    window.set_project(store)
    window._select_layer_id(layer.id)
    window.show()
    qtbot.wait(50)

    window._set_canvas_tool("brush")
    window.brush_size_spin.setValue(73)
    position = window.canvas.mapFromScene(QPointF(60, 60))
    qtbot.mouseMove(window.canvas.viewport(), pos=position)

    assert window.canvas._brush_preview.isVisible()
    assert window.canvas._brush_preview.rect().width() == 73
    assert window.canvas._brush_preview.pen().color() == QColor("#62c6ff")
    assert window.settings_store.load().brush_size == 73

    window._set_canvas_tool("eraser")
    outline = window.canvas._mask_pixmap.toImage()
    assert window.canvas._brush_preview.pen().color() == QColor("#ff6b6e")
    assert window.canvas._mask.opacity() == 1.0
    assert outline.pixelColor(60, 60).alpha() == 0
    assert outline.pixelColor(18, 60).alpha() > 0

    window._set_canvas_tool("pan")
    assert window.canvas._mask.opacity() == 0.62
    assert not window.canvas._brush_preview.isVisible()


def test_operation_log_groups_steps_and_prints_elapsed_time(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    delivered: list[str] = []

    def operation(progress, _cancel):
        progress("准备输入", 0.1)
        progress("建立图层 1/2", 0.5)
        progress("建立图层 2/2", 0.9)
        progress("日志测试完成", 1.0)
        return "done"

    window._start_task("日志测试", operation, delivered.append)
    qtbot.waitUntil(lambda: delivered == ["done"], timeout=5000)

    log = window.operation_log.toPlainText()
    assert "开始：日志测试" in log
    assert "准备输入；耗时" in log
    assert log.count("融合 Alpha 并建立图层；耗时") == 1
    assert "日志测试完成" in log
    assert "日志测试 完成；总耗时" in log
    assert window.dockWidgetArea(window.operation_log_dock) == Qt.DockWidgetArea.BottomDockWidgetArea
