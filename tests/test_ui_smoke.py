from PIL import Image, ImageDraw
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFileDialog, QMessageBox

from tests.helpers import make_ui
from uisep.config import SettingsStore
from uisep.domain.models import Bounds, LayerKind
from uisep.domain.project import ProjectStore
from uisep.ui.canvas import _make_selection_outline
from uisep.ui.main_window import MainWindow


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

    window.element_overlay_action.trigger()

    assert window._element_overlay_mode == "checked"
    assert window.element_overlay_action.text() == "元素覆盖：勾选"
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

    window.element_overlay_action.trigger()
    assert window._element_overlay_mode == "all"
    assert window.element_overlay_action.text() == "元素覆盖：全部"
    assert window.canvas.element_overlay_visible
    assert window._element_overlay_image.getpixel((174, 96))[3] > 0
    window.canvas.elementClicked.emit(174, 96)
    qtbot.waitUntil(
        lambda: {layer.id for layer in window.selected_layers()} == {second.id, hidden.id}
    )

    window.element_overlay_action.trigger()
    assert window._element_overlay_mode == "off"
    assert window.element_overlay_action.text() == "元素覆盖：关闭"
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
    window.element_overlay_action.trigger()
    window.canvas.elementClicked.emit(20, 20)
    window.canvas.elementClicked.emit(90, 60)
    qtbot.waitUntil(lambda: len(window.selected_layers()) == 2)

    window.merge_selected()

    qtbot.waitUntil(lambda: len(store.manifest.layers) == 4)
    qtbot.waitUntil(lambda: len(window.selected_layers()) == 1)
    assert not store.manifest.layer(first.id).visible
    assert not store.manifest.layer(second.id).visible
    assert window.selected_layer().name == "first + second"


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
