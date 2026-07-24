from __future__ import annotations

import colorsys
import re
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from time import monotonic

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw
from PySide6.QtCore import QObject, QSignalBlocker, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent, QColor, QFont, QKeySequence, QUndoStack
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFontComboBox,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QToolBar,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from uisep.config import AppSettings, SettingsStore
from uisep.core.image_ops import (
    color_crop_mask,
    compose_project,
    error_heatmap,
    refine_mask,
    safe_slug,
    sha256_file,
)
from uisep.domain.models import BlendMode, Bounds, LayerKind, LayerNode, NineSliceStatus
from uisep.domain.project import ProjectStore
from uisep.exporting.exporter import ProjectExporter
from uisep.exporting.layer_png import export_layer_png
from uisep.paths import app_data_root
from uisep.services.analysis import AnalysisOptions, AnalysisPipeline, LayerRecognitionResult
from uisep.services.comfyui import ComfyUIBackend
from uisep.services.generation import GenerationService
from uisep.services.llama_runtime import LlamaRuntimeManager
from uisep.ui.about_dialog import AboutDialog
from uisep.ui.alignment_dialog import AlignmentDialog
from uisep.ui.canvas import CanvasView
from uisep.ui.commands import (
    LayerBatchPresenceCommand,
    LayerPresenceCommand,
    LayerStateCommand,
    MaskEditCommand,
)
from uisep.ui.mask_refine_dialog import MaskRefineDialog
from uisep.ui.settings_dialog import SettingsDialog


class TaskWorker(QObject):
    succeeded = Signal(object)
    failed = Signal(str)
    finished = Signal()
    progress = Signal(str, object)

    def __init__(
        self, function: Callable[[Callable[[str, float | None], None], Event], object], cancel: Event
    ) -> None:
        super().__init__()
        self.function = function
        self.cancel = cancel

    @Slot()
    def run(self) -> None:
        try:
            result = self.function(lambda message, value: self.progress.emit(message, value), self.cancel)
            self.succeeded.emit(result)
        except Exception as error:
            self.failed.emit(f"{error}\n\n{traceback.format_exc()}")
        finally:
            self.finished.emit()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.settings_store = SettingsStore()
        self.settings = self.settings_store.load()
        self.comfy_backend = self._create_comfy_backend(self.settings)
        self.llama_runtime = LlamaRuntimeManager()
        self.store: ProjectStore | None = None
        self.undo_stack = QUndoStack(self)
        self._refreshing = False
        self._busy = False
        self._thread: QThread | None = None
        self._worker: TaskWorker | None = None
        self._cancel: Event | None = None
        self._task_callback: Callable[[object], None] | None = None
        self._task_result: object = None
        self._task_error: str | None = None
        self._refresh_scheduled = False
        self._completion_dialog: QMessageBox | None = None
        self._element_overlay_mode = "off"
        self._view_mode = "original"
        self._element_overlay_image: Image.Image | None = None
        self._element_hit_map: np.ndarray | None = None
        self._element_hit_ids: dict[int, str] = {}
        self._sam_bounds: Bounds | None = None
        self._positive_points: list[tuple[int, int]] = []
        self._negative_points: list[tuple[int, int]] = []
        self._task_name = ""
        self._task_started_at: float | None = None
        self._task_step_key = ""
        self._task_step_label = ""
        self._task_step_started_at: float | None = None
        self._pending_layer_recognition: list[tuple[str, str]] = []
        self.setWindowTitle("UI Separator")
        self.resize(1540, 920)
        self.setMinimumSize(1060, 680)
        self.canvas = CanvasView()
        self.setCentralWidget(self.canvas)
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_right_dock()
        self._build_status()
        self._connect_canvas()
        self.autosave = QTimer(self)
        self.autosave.timeout.connect(self.auto_save)
        self.autosave.start(self.settings.autosave_seconds * 1000)
        self._update_enabled_state()

    # ---------- construction ----------
    def _action(self, text: str, slot: Callable, shortcut: str | QKeySequence | None = None) -> QAction:
        action = QAction(text, self)
        action.triggered.connect(slot)
        if shortcut:
            action.setShortcut(shortcut)
        return action

    def _build_actions(self) -> None:
        self.new_action = self._action("新建工程…", self.new_project, QKeySequence.StandardKey.New)
        self.open_action = self._action("打开工程…", self.open_project, QKeySequence.StandardKey.Open)
        self.save_action = self._action("保存", self.save_project, QKeySequence.StandardKey.Save)
        self.reference_action = self._action("添加参考图…", self.add_reference)
        self.export_action = self._action("导出游戏素材…", self.export_project, "Ctrl+Shift+E")
        self.export_layer_png_action = self._action(
            "导出选中图层 PNG…", self.export_selected_layer_png
        )
        self.exit_action = self._action("退出", self.close)
        self.analyse_action = self._action("自动拆分", self.run_analysis, "F5")
        self.sam_action = self._action("应用 SAM 提示", self.apply_sam_prompts, "Ctrl+Enter")
        self.clear_prompts_action = self._action(
            "清空提示", lambda: self.clear_sam_prompts(), "Esc"
        )
        self.clear_prompts_action.setToolTip("清空全部正点、负点和框选提示")
        self.refine_action = self._action("掩码精修…", self.refine_selected_mask)
        self.split_action = self._action("按连通区域拆分", self.split_selected)
        self.merge_action = self._action("合并选中图层", self.merge_selected)
        self.delete_action = self._action("删除图层", self.delete_selected, QKeySequence.StandardKey.Delete)
        self.background_action = self._action("补全当前掩码区域…", self.generate_background)
        self.element_action = self._action("补全选中元素…", self.generate_element)
        self.settings_action = self._action("设置与模型…", self.open_settings)
        self.about_action = self._action("关于…", lambda: AboutDialog(self).exec())
        self.fit_action = self._action("适合窗口", self.canvas.fit_image, "0")
        self.sam_action.setIconText("应用 SAM")
        self.refine_action.setIconText("掩码精修")
        self.background_action.setIconText("背景补全")
        self.element_action.setIconText("元素补全")

        self.element_overlay_group = QActionGroup(self)
        self.element_overlay_group.setExclusive(True)
        self.element_overlay_actions: dict[str, QAction] = {}
        for label, mode, tooltip in (
            ("不显示", "off", "关闭彩色元素覆盖层"),
            ("已勾选", "checked", "用不同颜色显示图层树中已勾选为可见的元素"),
            ("全部", "all", "用不同颜色显示全部元素，包括未勾选的元素"),
        ):
            action = QAction(label, self)
            action.setCheckable(True)
            action.setData(mode)
            action.setToolTip(tooltip)
            action.setChecked(mode == "off")
            action.triggered.connect(
                lambda _checked=False, value=mode: self._set_element_overlay_mode(value)
            )
            self.element_overlay_group.addAction(action)
            self.element_overlay_actions[mode] = action

        self.view_mode_group = QActionGroup(self)
        self.view_mode_group.setExclusive(True)
        self.view_mode_actions: dict[str, QAction] = {}
        for label, mode, tooltip in (
            ("原图", "original", "显示只读原始效果图"),
            ("选中图层", "selected", "只显示当前选中图层，不叠加选中蒙版或彩色覆盖"),
            ("重合成", "composite", "显示当前可见图层的重合成结果"),
            ("误差热图", "heatmap", "显示原图与重合成结果之间的误差"),
        ):
            action = QAction(label, self)
            action.setCheckable(True)
            action.setData(mode)
            action.setToolTip(tooltip)
            action.setChecked(mode == "original")
            action.triggered.connect(lambda _checked=False, value=mode: self._set_view_mode(value))
            self.view_mode_group.addAction(action)
            self.view_mode_actions[mode] = action

        self.undo_action = self.undo_stack.createUndoAction(self, "撤销")
        self.undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self.redo_action = self.undo_stack.createRedoAction(self, "重做")
        self.redo_action.setShortcut(QKeySequence.StandardKey.Redo)

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("文件")
        for action in (
            self.new_action,
            self.open_action,
            self.save_action,
            self.reference_action,
            self.export_action,
            self.export_layer_png_action,
            self.exit_action,
        ):
            file_menu.addAction(action)
        edit = self.menuBar().addMenu("编辑")
        edit.addActions([self.undo_action, self.redo_action, self.delete_action])
        process = self.menuBar().addMenu("处理")
        process.addActions(
            [
                self.analyse_action,
                self.sam_action,
                self.clear_prompts_action,
                self.refine_action,
                self.split_action,
                self.merge_action,
                self.background_action,
                self.element_action,
            ]
        )
        view = self.menuBar().addMenu("视图")
        view.addAction(self.fit_action)
        canvas_mode = view.addMenu("画布显示")
        canvas_mode.addActions(list(self.view_mode_actions.values()))
        element_overlay = view.addMenu("元素覆盖")
        element_overlay.addActions(list(self.element_overlay_actions.values()))
        tools = self.menuBar().addMenu("工具")
        tools.addAction(self.settings_action)
        help_menu = self.menuBar().addMenu("帮助")
        help_menu.addAction(self.about_action)

    def _build_toolbar(self) -> None:
        project_toolbar = self.project_toolbar = QToolBar("工程与自动处理", self)
        project_toolbar.setObjectName("projectToolbar")
        project_toolbar.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, project_toolbar)
        project_toolbar.addActions([self.new_action, self.open_action, self.save_action])
        project_toolbar.addSeparator()
        project_toolbar.addWidget(QLabel("候选 "))
        self.analysis_mode_combo = QComboBox()
        self.analysis_mode_combo.addItem("快速", "quick")
        self.analysis_mode_combo.addItem("全量", "exhaustive")
        self.analysis_mode_combo.addItem("混合", "hybrid")
        selected_mode = self.analysis_mode_combo.findData(self.settings.analysis_candidate_mode)
        self.analysis_mode_combo.setCurrentIndex(max(0, selected_mode))
        self.analysis_mode_combo.setToolTip(
            "快速：语义框和基础轮廓；全量：SAM2.1 官方自动掩码；"
            "混合：合并快速候选、SAM2.1、语义和 OCR。"
        )
        self.analysis_mode_combo.currentIndexChanged.connect(self._analysis_mode_changed)
        project_toolbar.addWidget(self.analysis_mode_combo)
        project_toolbar.addAction(self.analyse_action)
        project_toolbar.addSeparator()
        project_toolbar.addAction(self.export_action)

        self.addToolBarBreak(Qt.ToolBarArea.TopToolBarArea)
        mask_toolbar = self.mask_toolbar = QToolBar("选择与掩码", self)
        mask_toolbar.setObjectName("maskToolbar")
        mask_toolbar.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, mask_toolbar)
        mask_toolbar.addWidget(QLabel("工具 "))
        self.canvas_tool_group = QActionGroup(self)
        self.canvas_tool_group.setExclusive(True)
        for label, tool, shortcut in (
            ("平移", "pan", "1"),
            ("框选", "box", "2"),
            ("套索", "lasso", "3"),
            ("正点", "positive", "4"),
            ("负点", "negative", "5"),
            ("画笔", "brush", "6"),
            ("橡皮", "eraser", "7"),
        ):
            action = QAction(label, self)
            action.setCheckable(True)
            action.setShortcut(shortcut)
            action.setData(tool)
            if tool == "pan":
                action.setChecked(True)
            if tool in {"positive", "negative"}:
                action.setToolTip("左键添加提示点；右键点击点附近删除；Esc 清空全部提示")
            action.triggered.connect(lambda checked=False, value=tool: self._set_canvas_tool(value))
            self.canvas_tool_group.addAction(action)
            mask_toolbar.addAction(action)
        mask_toolbar.addSeparator()
        mask_toolbar.addWidget(QLabel("大小 "))
        self.brush_size_spin = QSpinBox()
        self.brush_size_spin.setRange(1, 256)
        self.brush_size_spin.setValue(self.settings.brush_size)
        self.brush_size_spin.setSuffix(" px")
        self.brush_size_spin.setToolTip("画布圆圈显示实际像素直径；该数值会自动记住")
        self.brush_size_spin.valueChanged.connect(self._set_brush_size)
        self.canvas.set_brush_size(self.settings.brush_size)
        mask_toolbar.addWidget(self.brush_size_spin)
        mask_toolbar.addSeparator()
        mask_toolbar.addAction(self.clear_prompts_action)
        mask_toolbar.addAction(self.sam_action)
        mask_toolbar.addAction(self.refine_action)

        self.addToolBarBreak(Qt.ToolBarArea.TopToolBarArea)
        view_toolbar = self.view_toolbar = QToolBar("视图与补全", self)
        view_toolbar.setObjectName("viewToolbar")
        view_toolbar.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, view_toolbar)
        view_toolbar.addAction(self.fit_action)
        view_toolbar.addSeparator()
        view_toolbar.addWidget(QLabel("元素覆盖 "))
        for mode in ("off", "checked", "all"):
            view_toolbar.addAction(self.element_overlay_actions[mode])
        view_toolbar.addSeparator()
        view_toolbar.addWidget(QLabel("画布 "))
        for mode in ("original", "selected", "composite", "heatmap"):
            view_toolbar.addAction(self.view_mode_actions[mode])
        view_toolbar.addSeparator()
        view_toolbar.addWidget(QLabel("补全 "))
        view_toolbar.addAction(self.background_action)
        view_toolbar.addAction(self.element_action)

    def _analysis_mode_changed(self, _index: int) -> None:
        mode = self.analysis_mode_combo.currentData()
        if mode not in {"quick", "exhaustive", "hybrid"}:
            return
        self.settings.analysis_candidate_mode = mode
        self.settings_store.save(self.settings)
        labels = {"quick": "快速", "exhaustive": "全量", "hybrid": "混合"}
        if hasattr(self, "status_label"):
            self.status_label.setText(f"候选模式已切换为：{labels[mode]}")

    def _build_right_dock(self) -> None:
        dock = QDockWidget("工程", self)
        dock.setObjectName("projectDock")
        dock.setMinimumWidth(320)
        tabs = QTabWidget()
        tabs.addTab(self._layers_page(), "图层")
        tabs.addTab(self._properties_page(), "属性")
        tabs.addTab(self._review_page(), "待确认")
        tabs.addTab(self._generation_page(), "生成版本")
        dock.setWidget(tabs)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

    def _layers_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.layer_tree = QTreeWidget()
        self.layer_tree.setHeaderLabels(["图层", "类型", "置信度"])
        self.layer_tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.layer_tree.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.layer_tree.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.layer_tree.setAlternatingRowColors(True)
        self.layer_tree.itemSelectionChanged.connect(self._selection_changed)
        self.layer_tree.itemChanged.connect(self._tree_item_changed)
        self.layer_tree.model().rowsMoved.connect(lambda *_: QTimer.singleShot(0, self._sync_tree_order))
        layout.addWidget(self.layer_tree)
        row = QHBoxLayout()
        add_group = QPushButton("新建组")
        add_group.clicked.connect(self.add_group)
        split = QPushButton("拆分")
        split.clicked.connect(self.split_selected)
        merge = QPushButton("合并")
        merge.clicked.connect(self.merge_selected)
        remove = QPushButton("删除")
        remove.clicked.connect(self.delete_selected)
        for button in (add_group, split, merge, remove):
            row.addWidget(button)
        layout.addLayout(row)
        self.export_layer_png_button = QPushButton("导出选中图层 PNG…")
        self.export_layer_png_button.setToolTip("按非透明像素的最小边界导出透明 PNG，不保留空白边距")
        self.export_layer_png_button.clicked.connect(self.export_selected_layer_png)
        layout.addWidget(self.export_layer_png_button)
        return page

    def _properties_page(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        self.prop_name = QLineEdit()
        self.prop_kind = QComboBox()
        for kind in LayerKind:
            self.prop_kind.addItem(kind.value, kind.value)
        self.prop_visible = QCheckBox("显示")
        self.prop_locked = QCheckBox("锁定")
        self.prop_review = QCheckBox("待确认")
        self.prop_opacity = QDoubleSpinBox()
        self.prop_opacity.setRange(0, 100)
        self.prop_opacity.setSuffix(" %")
        self.prop_opacity.setDecimals(1)
        self.prop_blend = QComboBox()
        for mode in BlendMode:
            self.prop_blend.addItem(mode.value, mode.value)
        self.nine_status = QComboBox()
        for state in NineSliceStatus:
            self.nine_status.addItem(state.value, state.value)
        self.nine_left = self._slice_spin()
        self.nine_top = self._slice_spin()
        self.nine_right = self._slice_spin()
        self.nine_bottom = self._slice_spin()
        self.text_content = QPlainTextEdit()
        self.text_content.setMaximumHeight(90)
        self.text_font = QFontComboBox()
        self.text_size = QDoubleSpinBox()
        self.text_size.setRange(4, 512)
        self.text_size.setSuffix(" px")
        apply_button = QPushButton("应用属性")
        apply_button.clicked.connect(self.apply_properties)
        form.addRow("名称", self.prop_name)
        form.addRow("类别", self.prop_kind)
        form.addRow("状态", self.prop_visible)
        form.addRow("", self.prop_locked)
        form.addRow("", self.prop_review)
        form.addRow("透明度", self.prop_opacity)
        form.addRow("混合模式", self.prop_blend)
        form.addRow("九宫格状态", self.nine_status)
        form.addRow("九宫格左", self.nine_left)
        form.addRow("九宫格上", self.nine_top)
        form.addRow("九宫格右", self.nine_right)
        form.addRow("九宫格下", self.nine_bottom)
        form.addRow("文字", self.text_content)
        form.addRow("字体", self.text_font)
        form.addRow("字号", self.text_size)
        form.addRow("", apply_button)
        return page

    @staticmethod
    def _slice_spin() -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(0, 8192)
        spin.setSuffix(" px")
        return spin

    def _review_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.review_list = QListWidget()
        self.review_list.itemActivated.connect(self._activate_layer_item)
        layout.addWidget(QLabel("低置信度、掩码冲突和未确认九宫格会出现在这里。"))
        layout.addWidget(self.review_list)
        confirm = QPushButton("确认选中项")
        confirm.clicked.connect(self.confirm_review_item)
        layout.addWidget(confirm)
        return page

    def _generation_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.generation_list = QListWidget()
        layout.addWidget(QLabel("生成内容始终保留为候选，不会覆盖已确认素材。"))
        layout.addWidget(self.generation_list)
        accept = QPushButton("将选中候选加入图层")
        accept.clicked.connect(self.accept_generation)
        layout.addWidget(accept)
        return page

    def _build_status(self) -> None:
        self.operation_log_dock = QDockWidget("操作日志", self)
        self.operation_log_dock.setObjectName("operation-log")
        self.operation_log_dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        self.operation_log_dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.operation_log = QPlainTextEdit()
        self.operation_log.setReadOnly(True)
        self.operation_log.setMaximumBlockCount(200)
        self.operation_log.setMinimumHeight(68)
        self.operation_log.setMaximumHeight(105)
        self.operation_log.setPlaceholderText("任务执行步骤和耗时会显示在这里")
        self.operation_log_dock.setWidget(self.operation_log)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.operation_log_dock)
        self.status_label = QLabel("就绪")
        self.progress = QProgressBar()
        self.progress.setFixedWidth(220)
        self.progress.setRange(0, 100)
        self.progress.hide()
        self.cancel_button = QPushButton("取消")
        self.cancel_button.clicked.connect(self.cancel_task)
        self.cancel_button.hide()
        self.coordinate_label = QLabel("")
        self.statusBar().addWidget(self.status_label, 1)
        self.statusBar().addPermanentWidget(self.coordinate_label)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().addPermanentWidget(self.cancel_button)

    def _connect_canvas(self) -> None:
        self.canvas.boxSelected.connect(self._box_selected)
        self.canvas.pointAdded.connect(self._point_added)
        self.canvas.brushStroke.connect(self._brush_stroke)
        self.canvas.lassoSelected.connect(self._lasso_selected)
        self.canvas.elementClicked.connect(self._element_overlay_clicked)
        self.canvas.promptRemoved.connect(self._prompt_removed)
        self.canvas.cursorPosition.connect(lambda x, y: self.coordinate_label.setText(f"x {x}  y {y}"))

    def _set_canvas_tool(self, tool: str) -> None:
        previous = self.canvas.tool
        self.canvas.set_tool(tool)
        if tool in {"brush", "eraser"} or previous == "eraser":
            self.refresh_canvas()

    @Slot(int)
    def _set_brush_size(self, value: int) -> None:
        self.canvas.set_brush_size(value)
        if self.settings.brush_size == value:
            return
        self.settings.brush_size = value
        try:
            self.settings_store.save(self.settings)
        except OSError as error:
            self.status_label.setText(f"无法记住画笔/橡皮大小：{error}")

    # ---------- project lifecycle ----------
    def new_project(self) -> None:
        source, _ = QFileDialog.getOpenFileName(
            self, "选择 UI 效果图", "", "图片 (*.png *.jpg *.jpeg *.webp)"
        )
        if not source:
            return
        target, _ = QFileDialog.getSaveFileName(
            self, "保存工程", str(Path(source).with_suffix(".uisep")), "UI Separator 工程 (*.uisep)"
        )
        if not target:
            return
        try:
            self.set_project(ProjectStore.create(Path(target), Path(source)))
        except Exception as error:
            QMessageBox.critical(self, "无法新建工程", str(error))

    def open_project(self) -> None:
        initial = self.settings.last_project_directory
        if initial and not Path(initial).is_dir():
            initial = ""
        folder = QFileDialog.getExistingDirectory(self, "选择 .uisep 工程目录", initial)
        if not folder:
            return
        try:
            self.set_project(ProjectStore.load(Path(folder)))
            self.settings.last_project_directory = str(Path(folder).resolve().parent)
            try:
                self.settings_store.save(self.settings)
            except OSError as error:
                self.status_label.setText(f"工程已打开，但无法记住文件夹：{error}")
        except Exception as error:
            QMessageBox.critical(self, "无法打开工程", str(error))

    def set_project(self, store: ProjectStore) -> None:
        if self.store and self.store.dirty:
            self.store.save()
        self.store = store
        self._invalidate_element_overlay()
        self.undo_stack.clear()
        self._positive_points.clear()
        self._negative_points.clear()
        self._sam_bounds = None
        self._pending_layer_recognition.clear()
        self.canvas.clear_prompts()
        self.setWindowTitle(f"{store.manifest.name} — UI Separator")
        self.refresh_all(fit=True)
        self._update_enabled_state()

    def save_project(self) -> None:
        if not self.store:
            return
        try:
            self.store.save()
            self.status_label.setText("工程已保存")
        except Exception as error:
            QMessageBox.critical(self, "保存失败", str(error))

    def auto_save(self) -> None:
        if self.store and self.store.dirty and not self._busy:
            try:
                self.store.save()
                self.status_label.setText("已自动保存")
            except OSError as error:
                self.status_label.setText(f"自动保存失败：{error}")

    def add_reference(self) -> None:
        if not self.store:
            return
        path, _ = QFileDialog.getOpenFileName(self, "添加参考图", "", "图片 (*.png *.jpg *.jpeg *.webp)")
        if not path:
            return
        try:
            record = self.store.add_reference(Path(path))
            message = "参考图已自动配准"
            if not record.alignment:
                dialog = AlignmentDialog(Path(path), self.store.main_source_path, self)
                if dialog.exec() == QDialog.DialogCode.Accepted and dialog.aligned and dialog.matrix:
                    destination = self.store.absolute(record.asset)
                    dialog.aligned.save(destination)
                    record.alignment = dialog.matrix
                    record.sha256 = sha256_file(destination)
                    message = "参考图已通过控制点配准"
                else:
                    message = "参考图已按画布缩放保存；未完成手动配准"
            self.store.save()
            QMessageBox.information(self, "参考图", message)
        except Exception as error:
            QMessageBox.critical(self, "参考图导入失败", str(error))

    def export_project(self) -> None:
        if not self.store:
            return
        folder = QFileDialog.getExistingDirectory(self, "选择导出目录")
        if not folder:
            return
        store = self.store

        def operation(progress, cancel):
            progress("正在导出 PNG、JSON、PSD 与质量报告", 0.1)
            result = ProjectExporter().export(store, Path(folder))
            progress("导出完成", 1.0)
            return result

        self._start_task("导出素材", operation, self._export_finished)

    def export_selected_layer_png(self) -> None:
        layers = self.selected_layers()
        if not self.store or not layers:
            QMessageBox.information(self, "导出图层 PNG", "请先在图层树中选择一个或多个图层。")
            return
        initial_directory = (
            Path(self.settings.last_project_directory)
            if self.settings.last_project_directory
            else self.store.root.parent
        )
        if not initial_directory.is_dir():
            initial_directory = self.store.root.parent

        if len(layers) > 1:
            selected_folder = QFileDialog.getExistingDirectory(
                self,
                "选择多个图层 PNG 的导出目录",
                str(initial_directory),
            )
            if not selected_folder:
                return
            destination_folder = Path(selected_folder)
            used_names = {path.name.lower() for path in destination_folder.iterdir()}
            exported: list[Path] = []
            failures: list[str] = []
            for layer in layers:
                stem = safe_slug(layer.name)
                candidate = f"{stem}.png"
                ordinal = 2
                while candidate.lower() in used_names:
                    candidate = f"{stem}-{ordinal}.png"
                    ordinal += 1
                used_names.add(candidate.lower())
                destination = destination_folder / candidate
                try:
                    export_layer_png(self.store, layer, destination)
                    exported.append(destination)
                except Exception as error:
                    failures.append(f"{layer.name}：{error}")
            if failures:
                QMessageBox.warning(
                    self,
                    "部分图层无法导出",
                    f"成功导出 {len(exported)} 个，失败 {len(failures)} 个：\n"
                    + "\n".join(failures),
                )
            if exported:
                self.status_label.setText(
                    f"已导出 {len(exported)} 个选中图层 PNG 到 {destination_folder}"
                )
            return

        layer = layers[0]
        suggested = initial_directory / f"{safe_slug(layer.name)}.png"
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "导出选中图层 PNG",
            str(suggested),
            "PNG 图片 (*.png)",
        )
        if not selected:
            return
        destination = Path(selected)
        if destination.suffix.lower() != ".png":
            destination = destination.with_suffix(".png")
        try:
            width, height = export_layer_png(self.store, layer, destination)
        except Exception as error:
            QMessageBox.critical(self, "无法导出图层 PNG", str(error))
            return
        self.status_label.setText(
            f"已导出“{layer.name}”：{destination.name}（{width} × {height} px，已去除透明空边）"
        )

    def _export_finished(self, result) -> None:
        QMessageBox.information(
            self,
            "导出完成",
            f"已导出到：\n{result.destination}\nPSD 后端：{result.psd_backend}\n警告：{len(result.warnings)} 项",
        )

    # ---------- automatic processing ----------
    def run_analysis(self) -> None:
        if not self.store:
            return
        store, settings = self.store, self.settings

        def operation(progress, cancel):
            pipeline = AnalysisPipeline(settings, comfy=self.comfy_backend, llama=self.llama_runtime)
            try:
                return pipeline.run(
                    store,
                    options=AnalysisOptions(
                        use_layered=False,
                        candidate_mode=settings.analysis_candidate_mode,
                        max_components=settings.max_auto_components,
                        sam2_points_per_crop=settings.sam2_points_per_crop,
                        sam2_points_per_batch=settings.sam2_points_per_batch,
                        sam2_crop_layers=settings.sam2_crop_layers,
                        sam2_pred_iou_threshold=settings.sam2_pred_iou_threshold,
                        sam2_stability_threshold=settings.sam2_stability_threshold,
                        sam2_minimum_area=settings.sam2_minimum_area,
                        sam2_maximum_masks=settings.sam2_maximum_masks,
                    ),
                    progress=progress,
                    cancel=cancel,
                )
            finally:
                pipeline.close()

        self._start_task("自动拆分", operation, self._analysis_finished)

    def _analysis_finished(self, result) -> None:
        if self.store and result.created_layer_ids:
            created: list[LayerNode] = []
            for layer_id in result.created_layer_ids:
                try:
                    created.append(self.store.manifest.layer(layer_id))
                except KeyError:
                    continue
            if created:
                self.undo_stack.push(
                    LayerBatchPresenceCommand(
                        self.store,
                        created,
                        self.schedule_refresh_all,
                        already_applied=True,
                        text="添加自动拆分图层",
                    )
                )
        self.refresh_all()
        mode_label = {
            "quick": "快速",
            "exhaustive": "全量",
            "hybrid": "混合",
        }.get(result.candidate_mode, result.candidate_mode)
        summary = (
            f"候选模式：{mode_label}\n识别候选：{result.proposal_count}\n"
            f"新建图层：{len(result.created_layer_ids)}\n"
            f"OCR 文字：{result.ocr_count}\n待检查冲突：{result.conflicts}\n警告：{len(result.warnings)}"
        )
        self.status_label.setText(
            f"自动拆分完成：{len(result.created_layer_ids)} 个图层，{len(result.warnings)} 项警告"
        )
        if self._completion_dialog:
            self._completion_dialog.close()
        dialog = QMessageBox(self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setIcon(QMessageBox.Icon.Information)
        dialog.setWindowTitle("自动拆分完成")
        dialog.setText(summary)
        dialog.setStandardButtons(QMessageBox.StandardButton.Ok)
        dialog.setModal(False)
        dialog.finished.connect(lambda _result: self._clear_completion_dialog(dialog))
        self._completion_dialog = dialog
        dialog.show()

    def _clear_completion_dialog(self, dialog: QMessageBox) -> None:
        if self._completion_dialog is dialog:
            self._completion_dialog = None

    def apply_sam_prompts(self) -> None:
        layer = self.selected_layer()
        if not self.store or not layer:
            QMessageBox.information(self, "SAM 修正", "请先选择一个图层。")
            return
        if layer.locked:
            QMessageBox.information(self, "SAM 修正", "该图层已锁定。")
            return
        store, settings = self.store, self.settings
        bounds = self._sam_bounds
        positives = list(self._positive_points)
        negatives = list(self._negative_points)
        before = self._layer_mask(layer)

        def operation(progress, cancel):
            pipeline = AnalysisPipeline(settings, comfy=self.comfy_backend, llama=self.llama_runtime)
            try:
                return pipeline.refine_layer_mask(
                    store,
                    layer.id,
                    bounds=bounds,
                    positive_points=positives,
                    negative_points=negatives,
                    progress=progress,
                    cancel=cancel,
                )
            finally:
                pipeline.close()

        def finished(mask):
            self.undo_stack.push(
                MaskEditCommand(store, layer.id, before, mask, self.refresh_all, "SAM 修正掩码")
            )
            self.clear_sam_prompts(announce=False)

        self._start_task("SAM 修正", operation, finished)

    # ---------- mask editing ----------
    def _box_selected(self, rect) -> None:
        if not self.store:
            return
        self._sam_bounds = Bounds(x=rect.x(), y=rect.y(), width=rect.width(), height=rect.height())
        layer = self.selected_layer()
        if layer is None:
            with Image.open(self.store.main_source_path) as source:
                mask = Image.new("L", source.size, 0)
            ImageDraw.Draw(mask).rectangle((rect.left(), rect.top(), rect.right(), rect.bottom()), fill=255)
            layer = self.store.add_layer_from_mask(mask, "手动框选", LayerKind.UNKNOWN, pending_review=True)
            self.undo_stack.push(
                LayerPresenceCommand(
                    self.store, layer, self.refresh_all, present_on_redo=True, text="新建框选图层"
                )
            )
            self._select_layer_id(layer.id)
            self._queue_layer_recognition(layer.id, layer.name)
        self.apply_sam_prompts()

    def _point_added(self, x: int, y: int, positive: bool) -> None:
        (self._positive_points if positive else self._negative_points).append((x, y))
        self._update_sam_prompt_status()

    def _prompt_removed(self, x: int, y: int, positive: bool) -> None:
        points = self._positive_points if positive else self._negative_points
        try:
            points.remove((x, y))
        except ValueError:
            return
        kind = "正点" if positive else "负点"
        self._update_sam_prompt_status(f"已删除一个{kind}")

    def _update_sam_prompt_status(self, prefix: str = "") -> None:
        message = (
            f"SAM 提示：{len(self._positive_points)} 个正点，{len(self._negative_points)} 个负点；"
            "按 Ctrl+Enter 应用，Esc 清空"
        )
        self.status_label.setText(f"{prefix}；{message}" if prefix else message)

    def clear_sam_prompts(self, *, announce: bool = True) -> None:
        self._positive_points.clear()
        self._negative_points.clear()
        self._sam_bounds = None
        self.canvas.clear_prompts()
        if announce:
            self.status_label.setText("已清空全部 SAM 提示")

    def _brush_stroke(self, points: object, erase: bool, size: int) -> None:
        layer = self.selected_layer()
        if not self.store or not layer or layer.locked:
            return
        before = self._layer_mask(layer)
        after = before.copy()
        coordinates = list(points)
        draw = ImageDraw.Draw(after)
        fill = 0 if erase else 255
        if len(coordinates) == 1:
            x, y = coordinates[0]
            radius = max(1, size // 2)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)
        else:
            draw.line(coordinates, fill=fill, width=size, joint="curve")
            radius = max(1, size // 2)
            for x, y in (coordinates[0], coordinates[-1]):
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)
        self.undo_stack.push(
            MaskEditCommand(
                self.store, layer.id, before, after, self.refresh_all, "擦除掩码" if erase else "绘制掩码"
            )
        )

    def _lasso_selected(self, points: object) -> None:
        if not self.store:
            return
        layer = self.selected_layer()
        if layer and layer.locked:
            return
        if layer:
            before = self._layer_mask(layer)
            after = before.copy()
            ImageDraw.Draw(after).polygon(list(points), fill=255)
            self.undo_stack.push(
                MaskEditCommand(self.store, layer.id, before, after, self.refresh_all, "套索添加掩码")
            )
            return
        mask = Image.new("L", (self.store.manifest.canvas.width, self.store.manifest.canvas.height), 0)
        ImageDraw.Draw(mask).polygon(list(points), fill=255)
        created = self.store.add_layer_from_mask(mask, "手动套索", LayerKind.UNKNOWN, pending_review=True)
        self.undo_stack.push(
            LayerPresenceCommand(
                self.store, created, self.refresh_all, present_on_redo=True, text="新建套索图层"
            )
        )
        self._select_layer_id(created.id)
        self._queue_layer_recognition(created.id, created.name)

    def _queue_layer_recognition(self, layer_id: str, placeholder_name: str) -> None:
        entry = (layer_id, placeholder_name)
        if entry not in self._pending_layer_recognition:
            self._pending_layer_recognition.append(entry)
        QTimer.singleShot(0, self._start_next_layer_recognition)

    def _start_next_layer_recognition(self) -> None:
        if self._busy or not self.store or not self._pending_layer_recognition:
            return
        layer_id, placeholder_name = self._pending_layer_recognition.pop(0)
        try:
            layer = self.store.manifest.layer(layer_id)
        except KeyError:
            QTimer.singleShot(0, self._start_next_layer_recognition)
            return
        if layer.name != placeholder_name:
            QTimer.singleShot(0, self._start_next_layer_recognition)
            return
        store, settings = self.store, self.settings

        def operation(progress, cancel):
            pipeline = AnalysisPipeline(settings, comfy=self.comfy_backend, llama=self.llama_runtime)
            try:
                return pipeline.recognize_layer(
                    store,
                    layer_id,
                    progress=progress,
                    cancel=cancel,
                )
            finally:
                pipeline.close()

        def finished(result: object) -> None:
            if not isinstance(result, LayerRecognitionResult):
                return
            try:
                current = store.manifest.layer(layer_id)
            except KeyError:
                return
            if current.name != placeholder_name:
                return
            before = current.model_copy(deep=True)
            after = current.model_copy(deep=True)
            after.name = self._unique_layer_name(result.name, excluding=layer_id)
            after.kind = result.kind
            after.confidence.semantic = max(after.confidence.semantic, result.confidence)
            after.notes.append(f"自动识别命名：{result.source}")
            if result.warning:
                after.notes.append(result.warning)
            self.undo_stack.push(
                LayerStateCommand(
                    store,
                    layer_id,
                    before,
                    after,
                    self.refresh_all,
                    "自动识别并命名图层",
                )
            )
            self._select_layer_id(layer_id)
            self.status_label.setText(f"已识别为“{after.name}”")

        self._start_task("识别并命名图层", operation, finished)

    def _unique_layer_name(self, name: str, *, excluding: str) -> str:
        assert self.store is not None
        used = {layer.name for layer in self.store.manifest.layers if layer.id != excluding}
        if name not in used:
            return name
        ordinal = 2
        while f"{name} {ordinal}" in used:
            ordinal += 1
        return f"{name} {ordinal}"

    def refine_selected_mask(self) -> None:
        layer = self.selected_layer()
        if not self.store or not layer:
            return
        if layer.locked:
            QMessageBox.information(self, "掩码精修", "当前图层已锁定，请先解除锁定。")
            return
        before = self._layer_mask(layer)
        if before.getbbox() is None:
            QMessageBox.information(self, "掩码精修", "当前图层没有可编辑的非空掩码。")
            return
        with Image.open(self.store.main_source_path) as opened:
            source = opened.convert("RGB")
        dialog = MaskRefineDialog(self, source=source, mask=before)
        after = before.copy()

        def preview(*_values: object) -> None:
            nonlocal after
            color_point, tolerance, connected = dialog.color_values()
            color_cropped = (
                color_crop_mask(
                    before,
                    source,
                    color_point,
                    tolerance,
                    connected=connected,
                )
                if color_point is not None
                else before
            )
            after = refine_mask(color_cropped, *dialog.values())
            dialog.set_mask_preview(after)
            self.canvas.set_element_overlay(None)
            self.canvas.set_mask(after, QColor(36, 180, 255, 210))
            self.canvas.viewport().update()

        dialog.values_changed.connect(preview)
        dialog.color_settings_changed.connect(preview)
        preview()
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        self.refresh_canvas()
        if not accepted:
            return
        if after.getbbox() is None:
            QMessageBox.information(self, "掩码精修", "调整结果为空，未修改图层。")
            return
        if ImageChops.difference(before, after).getbbox() is None:
            self.status_label.setText("掩码精修参数未改变，图层保持不变")
            return
        self.undo_stack.push(
            MaskEditCommand(self.store, layer.id, before, after, self.refresh_all, "精修掩码")
        )

    def _layer_mask(self, layer: LayerNode) -> Image.Image:
        assert self.store is not None
        size = (self.store.manifest.canvas.width, self.store.manifest.canvas.height)
        if layer.mask_asset and self.store.absolute(layer.mask_asset).exists():
            with Image.open(self.store.absolute(layer.mask_asset)) as opened:
                return opened.convert("L").resize(size)
        return Image.new("L", size, 0)

    def split_selected(self) -> None:
        layer = self.selected_layer()
        if not self.store or not layer:
            return
        mask = np.asarray(self._layer_mask(layer), dtype=np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8), 8)
        components = [index for index in range(1, count) if stats[index, cv2.CC_STAT_AREA] >= 16]
        if len(components) <= 1:
            QMessageBox.information(self, "拆分图层", "当前掩码只有一个有效连通区域。")
            return
        self.undo_stack.beginMacro("拆分图层")
        for ordinal, index in enumerate(components, 1):
            part = Image.fromarray(np.where(labels == index, 255, 0).astype(np.uint8), mode="L")
            created = self.store.add_layer_from_mask(
                part,
                f"{layer.name} {ordinal}",
                LayerKind(str(layer.kind)),
                pending_review=layer.pending_review,
            )
            self.undo_stack.push(
                LayerPresenceCommand(
                    self.store, created, self.refresh_all, present_on_redo=True, text="添加拆分图层"
                )
            )
        before = layer.model_copy(deep=True)
        after = layer.model_copy(deep=True)
        after.visible = False
        self.undo_stack.push(
            LayerStateCommand(self.store, layer.id, before, after, self.refresh_all, "隐藏原图层")
        )
        self.undo_stack.endMacro()

    def merge_selected(self) -> None:
        layers = self.selected_layers()
        if not self.store or len(layers) < 2:
            QMessageBox.information(self, "合并图层", "请按 Ctrl 或 Shift 选择至少两个图层。")
            return
        merged = Image.new("L", (self.store.manifest.canvas.width, self.store.manifest.canvas.height), 0)
        for layer in layers:
            merged = ImageChops.lighter(merged, self._element_mask(layer))
        created = self.store.add_layer_from_mask(
            merged, " + ".join(layer.name for layer in layers)[:80], LayerKind.UNKNOWN, pending_review=True
        )
        self.undo_stack.beginMacro("合并图层")
        self.undo_stack.push(
            LayerPresenceCommand(
                self.store,
                created,
                self.schedule_refresh_all,
                present_on_redo=True,
                text="添加合并图层",
            )
        )
        for layer in layers:
            before = layer.model_copy(deep=True)
            after = layer.model_copy(deep=True)
            after.visible = False
            self.undo_stack.push(
                LayerStateCommand(
                    self.store, layer.id, before, after, self.schedule_refresh_all, "隐藏原图层"
                )
            )
        self.undo_stack.endMacro()
        QTimer.singleShot(0, lambda: self._select_layer_id(created.id))

    # ---------- layer tree/properties ----------
    def selected_layers(self) -> list[LayerNode]:
        if not self.store:
            return []
        ids = [item.data(0, Qt.ItemDataRole.UserRole) for item in self.layer_tree.selectedItems()]
        layers_by_id = {layer.id: layer for layer in self.store.manifest.layers}
        return [layers_by_id[layer_id] for layer_id in ids if layer_id in layers_by_id]

    def selected_layer(self) -> LayerNode | None:
        layers = self.selected_layers()
        return layers[0] if layers else None

    def refresh_all(self, fit: bool = False) -> None:
        self._invalidate_element_overlay()
        self.refresh_tree()
        self.refresh_canvas(fit=fit)
        self.refresh_review()
        self.refresh_generations()
        self._load_properties()

    def schedule_refresh_all(self) -> None:
        """Coalesce refreshes and never delete tree items inside their signal handler."""

        if self._refresh_scheduled:
            return
        self._refresh_scheduled = True
        QTimer.singleShot(0, self._run_scheduled_refresh)

    def _run_scheduled_refresh(self) -> None:
        self._refresh_scheduled = False
        self.refresh_all()

    def refresh_tree(self) -> None:
        selected = {layer.id for layer in self.selected_layers()} if self.store else set()
        self._refreshing = True
        blocker = QSignalBlocker(self.layer_tree)
        try:
            self.layer_tree.clear()
            if self.store:
                by_parent: dict[str | None, list[LayerNode]] = {}
                ids = {layer.id for layer in self.store.manifest.layers}
                for layer in self.store.manifest.ordered_layers():
                    parent = layer.parent_id if layer.parent_id in ids else None
                    by_parent.setdefault(parent, []).append(layer)

                visited: set[str] = set()

                def append(parent_item: QTreeWidgetItem | None, parent_id: str | None) -> None:
                    for layer in by_parent.get(parent_id, []):
                        if layer.id in visited:
                            continue
                        visited.add(layer.id)
                        item = QTreeWidgetItem(
                            [layer.name, str(layer.kind), f"{layer.confidence.minimum:.0%}"]
                        )
                        item.setData(0, Qt.ItemDataRole.UserRole, layer.id)
                        item.setFlags(
                            item.flags()
                            | Qt.ItemFlag.ItemIsUserCheckable
                            | Qt.ItemFlag.ItemIsDragEnabled
                            | Qt.ItemFlag.ItemIsDropEnabled
                        )
                        item.setCheckState(
                            0, Qt.CheckState.Checked if layer.visible else Qt.CheckState.Unchecked
                        )
                        item.setToolTip(0, "\n".join(layer.notes))
                        if layer.pending_review:
                            item.setForeground(0, QColor("#ffb55b"))
                        if parent_item:
                            parent_item.addChild(item)
                        else:
                            self.layer_tree.addTopLevelItem(item)
                        append(item, layer.id)
                        item.setExpanded(True)
                        if layer.id in selected:
                            item.setSelected(True)

                append(None, None)
                for layer in self.store.manifest.ordered_layers():
                    if layer.id not in visited:
                        append(None, layer.parent_id)
            self.layer_tree.resizeColumnToContents(0)
        finally:
            del blocker
            self._refreshing = False

    def _tree_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._refreshing or not self.store or column != 0:
            return
        layer_id = item.data(0, Qt.ItemDataRole.UserRole)
        if not layer_id:
            return
        layer = self.store.manifest.layer(layer_id)
        visible = item.checkState(0) == Qt.CheckState.Checked
        if visible == layer.visible:
            return
        before, after = layer.model_copy(deep=True), layer.model_copy(deep=True)
        after.visible = visible
        self.undo_stack.push(
            LayerStateCommand(
                self.store, layer.id, before, after, self.schedule_refresh_all, "切换图层显隐"
            )
        )

    def _sync_tree_order(self) -> None:
        if self._refreshing or not self.store:
            return
        ordered: list[str] = []

        def visit(item: QTreeWidgetItem, parent_id: str | None) -> None:
            layer_id = item.data(0, Qt.ItemDataRole.UserRole)
            if layer_id:
                ordered.append(layer_id)
                self.store.manifest.layer(layer_id).parent_id = parent_id
            for index in range(item.childCount()):
                visit(item.child(index), layer_id)

        for index in range(self.layer_tree.topLevelItemCount()):
            visit(self.layer_tree.topLevelItem(index), None)
        self.store.update_layer_order(ordered)
        self._invalidate_element_overlay()
        self.refresh_canvas()

    def _selection_changed(self) -> None:
        if self._refreshing:
            return
        self._load_properties()
        self.refresh_canvas()
        if self._element_overlay_mode != "off":
            count = len(self.selected_layers())
            self.status_label.setText(f"彩色选择：已选 {count} 个元素；再次点击可取消，选好后点击“合并”")

    def _load_properties(self) -> None:
        layer = self.selected_layer()
        enabled = layer is not None
        for widget in (
            self.prop_name,
            self.prop_kind,
            self.prop_visible,
            self.prop_locked,
            self.prop_review,
            self.prop_opacity,
            self.prop_blend,
            self.nine_status,
            self.nine_left,
            self.nine_top,
            self.nine_right,
            self.nine_bottom,
            self.text_content,
            self.text_font,
            self.text_size,
        ):
            widget.setEnabled(enabled)
        if not layer:
            return
        self.prop_name.setText(layer.name)
        self.prop_kind.setCurrentIndex(max(0, self.prop_kind.findData(str(layer.kind))))
        self.prop_visible.setChecked(layer.visible)
        self.prop_locked.setChecked(layer.locked)
        self.prop_review.setChecked(layer.pending_review)
        self.prop_opacity.setValue(layer.opacity * 100)
        self.prop_blend.setCurrentIndex(max(0, self.prop_blend.findData(str(layer.blend_mode))))
        self.nine_status.setCurrentIndex(max(0, self.nine_status.findData(str(layer.nine_slice.status))))
        self.nine_left.setValue(layer.nine_slice.left)
        self.nine_top.setValue(layer.nine_slice.top)
        self.nine_right.setValue(layer.nine_slice.right)
        self.nine_bottom.setValue(layer.nine_slice.bottom)
        self.text_content.setPlainText(layer.text.content if layer.text else "")
        if layer.text:
            self.text_font.setCurrentFont(QFont(layer.text.style.font_family))
            self.text_size.setValue(layer.text.style.font_size)
        self.text_content.setEnabled(layer.text is not None)
        self.text_font.setEnabled(layer.text is not None)
        self.text_size.setEnabled(layer.text is not None)

    def apply_properties(self) -> None:
        layer = self.selected_layer()
        if not self.store or not layer:
            return
        before, after = layer.model_copy(deep=True), layer.model_copy(deep=True)
        after.name = self.prop_name.text().strip() or layer.name
        after.kind = self.prop_kind.currentData()
        after.visible = self.prop_visible.isChecked()
        after.locked = self.prop_locked.isChecked()
        after.pending_review = self.prop_review.isChecked()
        after.opacity = self.prop_opacity.value() / 100.0
        after.blend_mode = self.prop_blend.currentData()
        after.nine_slice.status = self.nine_status.currentData()
        after.nine_slice.left = self.nine_left.value()
        after.nine_slice.top = self.nine_top.value()
        after.nine_slice.right = self.nine_right.value()
        after.nine_slice.bottom = self.nine_bottom.value()
        if after.text:
            after.text.content = self.text_content.toPlainText()
            after.text.style.font_family = self.text_font.currentFont().family()
            after.text.style.font_size = self.text_size.value()
        self.undo_stack.push(
            LayerStateCommand(self.store, layer.id, before, after, self.refresh_all, "修改图层属性")
        )

    def add_group(self) -> None:
        if not self.store:
            return
        name, ok = QInputDialog.getText(self, "新建图层组", "组名称", text="新建组")
        if not ok:
            return
        layer = self.store.add_group(name.strip() or "新建组")
        self.undo_stack.push(
            LayerPresenceCommand(self.store, layer, self.refresh_all, present_on_redo=True, text="新建图层组")
        )

    def delete_selected(self) -> None:
        layers = self.selected_layers()
        if not self.store or not layers:
            return
        if any(layer.kind == LayerKind.BACKGROUND and layer.z_index == 0 for layer in layers):
            QMessageBox.information(self, "删除图层", "原始背景层是工程只读基准，不能删除。")
            return
        if (
            QMessageBox.question(
                self, "删除图层", f"删除选中的 {len(layers)} 个图层？素材文件会保留以便撤销。"
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        self.undo_stack.beginMacro("删除图层")
        for layer in layers:
            self.undo_stack.push(
                LayerPresenceCommand(
                    self.store, layer, self.refresh_all, present_on_redo=False, text="删除图层"
                )
            )
        self.undo_stack.endMacro()

    # ---------- review/generation ----------
    def refresh_review(self) -> None:
        self.review_list.clear()
        if not self.store:
            return
        for layer in self.store.manifest.ordered_layers():
            reasons = []
            if layer.pending_review:
                reasons.append("待确认")
            if str(layer.nine_slice.status) == NineSliceStatus.SUGGESTED:
                reasons.append("九宫格")
            if layer.confidence.minimum < 0.65:
                reasons.append(f"置信度 {layer.confidence.minimum:.0%}")
            if reasons:
                item = QListWidgetItem(f"{layer.name}  ·  {' / '.join(reasons)}")
                item.setData(Qt.ItemDataRole.UserRole, layer.id)
                self.review_list.addItem(item)

    def refresh_generations(self) -> None:
        self.generation_list.clear()
        if not self.store:
            return
        for record in reversed(self.store.manifest.generations):
            item = QListWidgetItem(f"{record.operation} · {record.status} · seed {record.seed}")
            item.setData(Qt.ItemDataRole.UserRole, record.id)
            item.setToolTip(record.prompt)
            self.generation_list.addItem(item)

    def _activate_layer_item(self, item: QListWidgetItem) -> None:
        self._select_layer_id(item.data(Qt.ItemDataRole.UserRole))

    def confirm_review_item(self) -> None:
        item = self.review_list.currentItem()
        if not item or not self.store:
            return
        layer = self.store.manifest.layer(item.data(Qt.ItemDataRole.UserRole))
        before, after = layer.model_copy(deep=True), layer.model_copy(deep=True)
        after.pending_review = False
        if str(after.nine_slice.status) == NineSliceStatus.SUGGESTED:
            after.nine_slice.status = NineSliceStatus.CONFIRMED
        after.confidence.semantic = max(0.75, after.confidence.semantic)
        after.confidence.mask = max(0.75, after.confidence.mask)
        after.confidence.alpha = max(0.75, after.confidence.alpha)
        after.confidence.order = max(0.75, after.confidence.order)
        self.undo_stack.push(
            LayerStateCommand(self.store, layer.id, before, after, self.refresh_all, "确认图层")
        )

    def generate_background(self) -> None:
        layer = self.selected_layer()
        if not self.store or not layer:
            QMessageBox.information(self, "生成式补全", "请先选择一个图层，将其掩码作为允许修改区域。")
            return
        prompt, ok = QInputDialog.getMultiLineText(
            self,
            "背景补全",
            "描述掩码后方应出现的干净背景",
            "延续周围游戏 UI 背景，移除前景元素，保持材质与光照一致",
        )
        if not ok or not prompt.strip():
            return
        store, settings, mask = self.store, self.settings, self._layer_mask(layer)

        def operation(progress, cancel):
            service = GenerationService(settings, comfy=self.comfy_backend)
            try:
                return service.inpaint_background(
                    store, mask, prompt.strip(), progress=progress, cancel=cancel
                )
            finally:
                service.close()

        self._start_task("背景补全", operation, lambda _record: self.refresh_generations())

    def generate_element(self) -> None:
        layer = self.selected_layer()
        if not self.store or not layer:
            return
        prompt, ok = QInputDialog.getMultiLineText(
            self,
            "元素补全",
            "描述被遮挡部分应如何延续",
            f"补全完整的 {layer.name}，保持现有颜色、纹理、轮廓和游戏 UI 风格",
        )
        if not ok or not prompt.strip():
            return
        store, settings, mask = self.store, self.settings, self._layer_mask(layer)

        def operation(progress, cancel):
            service = GenerationService(settings, comfy=self.comfy_backend)
            try:
                return service.complete_element(
                    store, layer.id, mask, prompt.strip(), progress=progress, cancel=cancel
                )
            finally:
                service.close()

        self._start_task("元素补全", operation, lambda _record: self.refresh_generations())

    def accept_generation(self) -> None:
        item = self.generation_list.currentItem()
        if not item or not self.store:
            return
        try:
            layer = GenerationService.accept_candidate(
                self.store, item.data(Qt.ItemDataRole.UserRole), visible=True
            )
            self.undo_stack.push(
                LayerPresenceCommand(
                    self.store, layer, self.refresh_all, present_on_redo=True, text="接受生成候选"
                )
            )
            self._select_layer_id(layer.id)
        except Exception as error:
            QMessageBox.critical(self, "无法接受候选", str(error))

    # ---------- canvas ----------
    def refresh_canvas(self, _value: object = None, *, fit: bool = False) -> None:
        if not self.store:
            self.canvas.set_mask(None)
            self.canvas.set_element_overlay(None)
            return
        try:
            mode = self._view_mode
            with Image.open(self.store.main_source_path) as opened:
                original = opened.convert("RGBA")
            if mode == "composite":
                display = compose_project(self.store.root, self.store.manifest)
            elif mode == "heatmap":
                display = error_heatmap(original, compose_project(self.store.root, self.store.manifest))
            elif mode == "selected":
                selected_ids = {layer.id for layer in self.selected_layers()}
                display = compose_project(
                    self.store.root,
                    self.store.manifest,
                    included_layer_ids=selected_ids,
                    respect_visibility=False,
                )
            else:
                display = original
            self.canvas.setUpdatesEnabled(False)
            try:
                self.canvas.set_image(display, fit=fit)
                if mode == "selected":
                    self.canvas.set_element_overlay(None)
                    self.canvas.set_mask(None)
                elif self._element_overlay_mode != "off":
                    self.canvas.set_element_overlay(self._get_element_overlay())
                    self.canvas.set_mask(
                        self._selected_element_mask(), QColor(255, 226, 66), outline=True
                    )
                else:
                    self.canvas.set_element_overlay(None)
                    layer = self.selected_layer()
                    mask = self._layer_mask(layer) if layer and layer.mask_asset else None
                    if self.canvas.tool == "eraser":
                        self.canvas.set_mask(mask, QColor(255, 91, 110), outline=True)
                    else:
                        self.canvas.set_mask(mask)
            finally:
                self.canvas.setUpdatesEnabled(True)
                self.canvas.viewport().update()
        except (OSError, ValueError) as error:
            self.status_label.setText(f"画布刷新失败：{error}")

    def _find_layer_item(self, layer_id: str) -> QTreeWidgetItem | None:
        iterator = self.layer_tree.invisibleRootItem()

        def find(parent: QTreeWidgetItem) -> QTreeWidgetItem | None:
            for index in range(parent.childCount()):
                child = parent.child(index)
                if child.data(0, Qt.ItemDataRole.UserRole) == layer_id:
                    return child
                nested = find(child)
                if nested:
                    return nested
            return None

        return find(iterator)

    def _select_layer_id(self, layer_id: str) -> None:
        item = self._find_layer_item(layer_id)
        if item:
            self.layer_tree.clearSelection()
            item.setSelected(True)
            self.layer_tree.scrollToItem(item)

    def _set_view_mode(self, mode: str) -> None:
        if mode not in self.view_mode_actions:
            return
        self._view_mode = mode
        action = self.view_mode_actions[mode]
        if not action.isChecked():
            action.setChecked(True)
        self.refresh_canvas()

    def _set_element_overlay_mode(self, mode: str) -> None:
        if mode not in self.element_overlay_actions:
            return
        self._element_overlay_mode = mode
        action = self.element_overlay_actions[mode]
        if not action.isChecked():
            action.setChecked(True)
        self._invalidate_element_overlay()
        if mode == "checked":
            self.status_label.setText("彩色选择：显示已勾选元素；点击元素可加入或取消多选")
        elif mode == "all":
            self.status_label.setText("彩色选择：显示全部元素（包括未勾选项）")
        else:
            self.status_label.setText("已关闭彩色元素选择")
        self.refresh_canvas()

    def _invalidate_element_overlay(self) -> None:
        self._element_overlay_image = None
        self._element_hit_map = None
        self._element_hit_ids = {}

    @staticmethod
    def _element_overlay_colour(index: int) -> tuple[int, int, int]:
        hue = (0.05 + index * 0.61803398875) % 1.0
        red, green, blue = colorsys.hsv_to_rgb(hue, 0.78, 1.0)
        return round(red * 255), round(green * 255), round(blue * 255)

    def _is_overlay_element(self, layer: LayerNode) -> bool:
        return bool(
            (layer.visible or self._element_overlay_mode == "all")
            and layer.kind not in {LayerKind.BACKGROUND, LayerKind.GROUP}
            and layer.bounds.width > 0
            and layer.bounds.height > 0
        )

    def _element_mask(self, layer: LayerNode) -> Image.Image:
        assert self.store is not None
        size = (self.store.manifest.canvas.width, self.store.manifest.canvas.height)
        if layer.mask_asset and self.store.absolute(layer.mask_asset).exists():
            return self._layer_mask(layer)
        if layer.rgba_asset and self.store.absolute(layer.rgba_asset).exists():
            with Image.open(self.store.absolute(layer.rgba_asset)) as opened:
                alpha = opened.convert("RGBA").getchannel("A")
            if alpha.size == size:
                return alpha
            target = (layer.bounds.width, layer.bounds.height)
            if alpha.size != target:
                alpha = alpha.resize(target)
            full = Image.new("L", size, 0)
            full.paste(alpha, (layer.bounds.x, layer.bounds.y))
            return full
        mask = Image.new("L", size, 0)
        ImageDraw.Draw(mask).rectangle(
            (layer.bounds.x, layer.bounds.y, layer.bounds.right - 1, layer.bounds.bottom - 1), fill=255
        )
        return mask

    def _get_element_overlay(self) -> Image.Image:
        assert self.store is not None
        if self._element_overlay_image is not None and self._element_hit_map is not None:
            return self._element_overlay_image
        width = self.store.manifest.canvas.width
        height = self.store.manifest.canvas.height
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        hit_map = np.zeros((height, width), dtype=np.uint32)
        hit_ids: dict[int, str] = {}
        alpha_table = [round(value * 0.58) for value in range(256)]
        element_index = 0
        for layer in self.store.manifest.ordered_layers():
            if not self._is_overlay_element(layer):
                continue
            mask = self._element_mask(layer)
            if mask.getbbox() is None:
                continue
            element_index += 1
            tint = Image.new("RGBA", (width, height), (*self._element_overlay_colour(element_index), 0))
            tint.putalpha(mask.point(alpha_table))
            overlay.alpha_composite(tint)
            hit_map[np.asarray(mask, dtype=np.uint8) > 16] = element_index
            hit_ids[element_index] = layer.id
        self._element_overlay_image = overlay
        self._element_hit_map = hit_map
        self._element_hit_ids = hit_ids
        return overlay

    def _selected_element_mask(self) -> Image.Image | None:
        if not self.store:
            return None
        size = (self.store.manifest.canvas.width, self.store.manifest.canvas.height)
        merged = Image.new("L", size, 0)
        for layer in self.selected_layers():
            if self._is_overlay_element(layer):
                merged = ImageChops.lighter(merged, self._element_mask(layer))
        return merged if merged.getbbox() is not None else None

    def _element_overlay_clicked(self, x: int, y: int) -> None:
        if not self.store or self._element_overlay_mode == "off":
            return
        self._get_element_overlay()
        if self._element_hit_map is None:
            return
        if not (0 <= x < self._element_hit_map.shape[1] and 0 <= y < self._element_hit_map.shape[0]):
            return
        layer_id = self._element_hit_ids.get(int(self._element_hit_map[y, x]))
        if layer_id:
            QTimer.singleShot(0, lambda value=layer_id: self._toggle_layer_selection(value))

    def _toggle_layer_selection(self, layer_id: str) -> None:
        if not self.store or self._element_overlay_mode == "off":
            return
        item = self._find_layer_item(layer_id)
        if item:
            item.setSelected(not item.isSelected())
            self.layer_tree.scrollToItem(item)

    # ---------- settings/background task plumbing ----------
    def open_settings(self) -> None:
        dialog = SettingsDialog(self.settings, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            previous_connection = (
                self.settings.comfy_url,
                self.settings.comfy_root,
                self.settings.comfy_api_key,
                self.settings.comfy_remote,
            )
            self.settings = dialog.settings()
            self.settings_store.save(self.settings)
            mode_index = self.analysis_mode_combo.findData(self.settings.analysis_candidate_mode)
            if mode_index >= 0:
                self.analysis_mode_combo.blockSignals(True)
                self.analysis_mode_combo.setCurrentIndex(mode_index)
                self.analysis_mode_combo.blockSignals(False)
            new_connection = (
                self.settings.comfy_url,
                self.settings.comfy_root,
                self.settings.comfy_api_key,
                self.settings.comfy_remote,
            )
            if new_connection != previous_connection:
                self.comfy_backend.close()
                self.comfy_backend = self._create_comfy_backend(self.settings)
            self.autosave.start(self.settings.autosave_seconds * 1000)
            self.status_label.setText("设置已保存")

    @staticmethod
    def _create_comfy_backend(settings: AppSettings) -> ComfyUIBackend:
        return ComfyUIBackend(
            settings.comfy_url,
            root=Path(settings.comfy_root),
            api_key=settings.comfy_api_key,
            remote=settings.comfy_remote,
            timeout=float(settings.analysis_timeout_seconds),
        )

    def _start_task(self, name: str, function, finished: Callable[[object], None]) -> None:
        if self._busy:
            QMessageBox.information(self, name, "已有任务正在运行。")
            return
        self._busy = True
        self._cancel = Event()
        self._task_callback = finished
        self._task_result = None
        self._task_error = None
        self._task_name = name
        self._task_started_at = monotonic()
        self._task_step_key = ""
        self._task_step_label = ""
        self._task_step_started_at = None
        self._append_operation_log(f"▶ 开始：{name}")
        self._thread = QThread(self)
        self._worker = TaskWorker(function, self._cancel)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._task_progress)
        self._worker.succeeded.connect(self._capture_task_success)
        self._worker.failed.connect(self._capture_task_failure)
        self._worker.finished.connect(self._thread.quit)
        self._worker.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._task_done)
        self._thread.finished.connect(self._thread.deleteLater)
        self._set_busy_ui(True, name)
        self._thread.start()

    @Slot(str, object)
    def _task_progress(self, message: str, value: object) -> None:
        self.status_label.setText(message)
        self._track_task_step(message, value)
        if value is None:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 100)
            self.progress.setValue(round(float(value) * 100))

    @Slot()
    def _task_done(self) -> None:
        callback = self._task_callback
        result = self._task_result
        error = self._task_error
        cancelled = bool(self._cancel and self._cancel.is_set())
        self._finish_task_step("✗" if error else "✓")
        elapsed = monotonic() - self._task_started_at if self._task_started_at is not None else 0.0
        if error:
            outcome = "已取消" if cancelled else f"失败：{error.splitlines()[0]}"
            self._append_operation_log(
                f"■ {self._task_name} {outcome}；总耗时 {self._format_elapsed(elapsed)}"
            )
        else:
            self._append_operation_log(
                f"■ {self._task_name} 完成；总耗时 {self._format_elapsed(elapsed)}"
            )
        self._busy = False
        self._set_busy_ui(False, "就绪")
        self._thread = None
        self._worker = None
        self._cancel = None
        self._task_callback = None
        self._task_result = None
        self._task_error = None
        self._task_name = ""
        self._task_started_at = None
        self._task_step_key = ""
        self._task_step_label = ""
        self._task_step_started_at = None
        QTimer.singleShot(0, lambda: self._complete_task(callback, result, error))

    def _complete_task(
        self,
        callback: Callable[[object], None] | None,
        result: object,
        error: str | None,
    ) -> None:
        self._deliver_task_result(callback, result, error)
        self._start_next_layer_recognition()

    def _append_operation_log(self, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.operation_log.appendPlainText(f"[{timestamp}] {message}")
        scroll = self.operation_log.verticalScrollBar()
        scroll.setValue(scroll.maximum())

    @staticmethod
    def _normalise_task_step(message: str) -> tuple[str, str]:
        label = re.sub(r"\s+\d+\s*/\s*\d+\s*$", "", message).strip()
        if label == "建立图层" or label == "融合 Alpha 并建立图层":
            return "建立图层", "融合 Alpha 并建立图层"
        return label, label

    @staticmethod
    def _format_elapsed(seconds: float) -> str:
        if seconds < 1:
            return f"{seconds:.2f} 秒"
        if seconds < 60:
            return f"{seconds:.1f} 秒"
        minutes, remainder = divmod(seconds, 60)
        return f"{int(minutes)} 分 {remainder:.1f} 秒"

    def _track_task_step(self, message: str, value: object) -> None:
        try:
            completed = value is not None and float(value) >= 1.0 and message.endswith("完成")
        except (TypeError, ValueError):
            completed = False
        if completed:
            self._finish_task_step()
            self._append_operation_log(f"✓ {message}")
            return
        key, label = self._normalise_task_step(message)
        if not key or key == self._task_step_key:
            return
        self._finish_task_step()
        self._task_step_key = key
        self._task_step_label = label
        self._task_step_started_at = monotonic()
        self._append_operation_log(f"… {label}")

    def _finish_task_step(self, marker: str = "✓") -> None:
        if not self._task_step_key or self._task_step_started_at is None:
            return
        elapsed = monotonic() - self._task_step_started_at
        self._append_operation_log(
            f"{marker} {self._task_step_label}；耗时 {self._format_elapsed(elapsed)}"
        )
        self._task_step_key = ""
        self._task_step_label = ""
        self._task_step_started_at = None

    @Slot(object)
    def _capture_task_success(self, result: object) -> None:
        self._task_result = result

    @Slot(str)
    def _capture_task_failure(self, details: str) -> None:
        self._task_error = details

    def _deliver_task_result(
        self,
        callback: Callable[[object], None] | None,
        result: object,
        error: str | None,
    ) -> None:
        if error is not None:
            self.refresh_all()
            self._task_failed(error)
            return
        if callback is None:
            return
        try:
            callback(result)
        except Exception as callback_error:
            self._task_failed(f"{callback_error}\n\n{traceback.format_exc()}")

    @Slot(str)
    def _task_failed(self, details: str) -> None:
        summary = details.split("\n", 1)[0]
        log_dir = app_data_root() / "logs"
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            project = str(self.store.root) if self.store else "未打开工程"
            with (log_dir / "task-errors.log").open("a", encoding="utf-8") as stream:
                stream.write(
                    f"\n[{datetime.now(UTC).isoformat()}] {project}\n{details.rstrip()}\n"
                )
        except OSError:
            pass
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle("任务失败")
        dialog.setText(summary)
        dialog.setInformativeText("工程已保留，可展开查看详情后重试。")
        dialog.setDetailedText(details)
        dialog.exec()
        self.status_label.setText(summary)

    def cancel_task(self) -> None:
        if self._cancel:
            self._cancel.set()
            self.comfy_backend.cancel()
            self.llama_runtime.stop()
            self.status_label.setText("正在取消任务…")

    def _set_busy_ui(self, busy: bool, label: str) -> None:
        self.progress.setVisible(busy)
        self.cancel_button.setVisible(busy)
        self.layer_tree.setEnabled(not busy)
        self.canvas.setEnabled(not busy)
        self.analysis_mode_combo.setEnabled(not busy)
        self._update_enabled_state()
        self.status_label.setText(label)

    def _update_enabled_state(self) -> None:
        has = self.store is not None
        for action in (
            self.save_action,
            self.reference_action,
            self.export_action,
            self.export_layer_png_action,
            self.analyse_action,
            self.sam_action,
            self.clear_prompts_action,
            self.refine_action,
            self.split_action,
            self.merge_action,
            self.delete_action,
            self.background_action,
            self.element_action,
            self.fit_action,
            *self.element_overlay_actions.values(),
            *self.view_mode_actions.values(),
        ):
            action.setEnabled(has and not self._busy)
        self.export_layer_png_button.setEnabled(has and not self._busy)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._busy:
            answer = QMessageBox.question(self, "退出", "任务仍在运行。取消任务并退出？")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.cancel_task()
            if self._thread:
                self._thread.quit()
                if not self._thread.wait(5000):
                    QMessageBox.information(self, "正在取消", "任务尚未安全停止，请稍后再关闭窗口。")
                    event.ignore()
                    return
        if self.store and self.store.dirty:
            try:
                self.store.save()
            except OSError:
                pass
        self.llama_runtime.stop()
        self.comfy_backend.close()
        event.accept()
