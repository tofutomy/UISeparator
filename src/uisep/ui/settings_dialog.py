from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from uisep.config import AppSettings
from uisep.services.llama_runtime import LlamaRuntimeManager
from uisep.services.model_registry import ModelDownloadManager, ModelRegistry
from uisep.services.sam2_automatic import Sam2AutomaticMaskService


class SettingsDialog(QDialog):
    def __init__(self, settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("设置与模型")
        self.resize(820, 600)
        self._original = settings
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        tabs.addTab(self._connection_tab(), "ComfyUI")
        tabs.addTab(self._runtime_tab(), "内置运行时")
        tabs.addTab(self._model_tab(), "模型管理")
        tabs.addTab(self._sam2_tab(), "全量分割")
        tabs.addTab(self._behaviour_tab(), "任务")
        layout.addWidget(tabs)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.refresh_models()

    def _path_row(self, value: str) -> tuple[QWidget, QLineEdit]:
        widget = QWidget()
        row = QHBoxLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit(value)
        button = QPushButton("浏览…")
        button.clicked.connect(lambda: self._browse(edit))
        row.addWidget(edit, 1)
        row.addWidget(button)
        return widget, edit

    def _connection_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        comfy_row, self.comfy_root = self._path_row(self._original.comfy_root)
        model_row, self.model_root = self._path_row(self._original.model_root)
        self.comfy_url = QLineEdit(self._original.comfy_url)
        self.comfy_remote = QCheckBox("这是远程 ComfyUI（素材会发送到该地址）")
        self.comfy_remote.setChecked(self._original.comfy_remote)
        self.comfy_key = QLineEdit(self._original.comfy_api_key)
        self.comfy_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.auto_start = QCheckBox("本地服务未运行时由应用启动")
        self.auto_start.setChecked(self._original.auto_start_comfy)
        form.addRow("ComfyUI 目录", comfy_row)
        form.addRow("模型根目录", model_row)
        form.addRow("服务地址", self.comfy_url)
        form.addRow("API Key", self.comfy_key)
        form.addRow("连接类型", self.comfy_remote)
        form.addRow("本地生命周期", self.auto_start)
        note = QLabel("远程模式只有在你明确运行任务后才会上传当前工程素材。")
        note.setWordWrap(True)
        form.addRow("", note)
        return page

    def _runtime_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        manager = LlamaRuntimeManager()
        status = manager.validate()
        state = "自检通过" if status.available else "未就绪"
        self.runtime_status = QLabel(
            f"版本：{status.version}\n状态：{state}\n位置：{status.executable.parent}\n"
            + ("\n".join(status.problems) if status.problems else "SHA256 与必需文件均已验证")
        )
        self.runtime_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.runtime_status.setWordWrap(True)
        layout.addWidget(self.runtime_status)
        note = QLabel(
            "llama-server 是应用内置组件，不提供外部路径选项。便携包会包含固定版本的 "
            "Windows CUDA 12.4 运行时；Qwen3-VL 权重仍放在模型根目录的 LLM 文件夹。"
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        return page

    def _model_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.model_table = QTableWidget(0, 4)
        self.model_table.setHorizontalHeaderLabels(["用途", "状态", "必需", "文件"])
        self.model_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.model_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.model_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.model_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.model_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.model_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.model_table)
        row = QHBoxLayout()
        refresh = QPushButton("重新扫描")
        refresh.clicked.connect(self.refresh_models)
        download = QPushButton("下载选中缺失模型…")
        download.clicked.connect(self.download_selected)
        row.addWidget(refresh)
        row.addWidget(download)
        row.addStretch(1)
        layout.addLayout(row)
        self.model_note = QLabel(
            "SAM 2.1 可从官方 Meta 模型页下载；SAM 3.1 权重需按其官方许可手动安装。"
        )
        self.model_note.setWordWrap(True)
        layout.addWidget(self.model_note)
        return page

    def _behaviour_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        self.timeout = QSpinBox()
        self.timeout.setRange(30, 3600)
        self.timeout.setSuffix(" 秒")
        self.timeout.setValue(self._original.analysis_timeout_seconds)
        self.autosave = QSpinBox()
        self.autosave.setRange(5, 600)
        self.autosave.setSuffix(" 秒")
        self.autosave.setValue(self._original.autosave_seconds)
        self.max_components = QSpinBox()
        self.max_components.setRange(4, 256)
        self.max_components.setValue(self._original.max_auto_components)
        self.candidate_mode = QComboBox()
        self.candidate_mode.addItem("快速：语义框 + 基础轮廓（默认）", "quick")
        self.candidate_mode.addItem("全量：SAM2.1 自动掩码", "exhaustive")
        self.candidate_mode.addItem("混合：SAM2.1、语义和 OCR", "hybrid")
        selected_mode = self.candidate_mode.findData(self._original.analysis_candidate_mode)
        self.candidate_mode.setCurrentIndex(max(0, selected_mode))
        self.candidate_mode.setToolTip(
            "默认快速模式耗时较短；全量模式使用官方 SAM2.1；混合模式兼顾语义名称与召回率。"
        )
        form.addRow("任务超时", self.timeout)
        form.addRow("自动保存间隔", self.autosave)
        form.addRow("自动组件上限", self.max_components)
        form.addRow("候选生成模式", self.candidate_mode)
        return page

    def _sam2_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        runtime = Sam2AutomaticMaskService(Path(self.comfy_root.text()))
        status = runtime.validate()
        runtime_text = (
            f"GPU Python：{status.python}\n"
            + ("运行时路径已找到" if status.available else "；".join(status.problems))
        )
        runtime_label = QLabel(runtime_text)
        runtime_label.setWordWrap(True)
        runtime_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.sam2_points_per_crop = QSpinBox()
        self.sam2_points_per_crop.setRange(8, 64)
        self.sam2_points_per_crop.setValue(self._original.sam2_points_per_crop)
        self.sam2_points_per_crop.setToolTip("每个裁剪边长上的采样点数；越大越容易发现小元素，但耗时更长。")
        self.sam2_points_per_batch = QSpinBox()
        self.sam2_points_per_batch.setRange(1, 256)
        self.sam2_points_per_batch.setValue(self._original.sam2_points_per_batch)
        self.sam2_points_per_batch.setToolTip("一次送入显卡的提示点数量；显存不足时降低。")
        self.sam2_crop_layers = QSpinBox()
        self.sam2_crop_layers.setRange(0, 2)
        self.sam2_crop_layers.setValue(self._original.sam2_crop_layers)
        self.sam2_crop_layers.setToolTip("额外多尺度裁剪层数；1 层适合 1080p UI。")
        self.sam2_pred_iou = QDoubleSpinBox()
        self.sam2_pred_iou.setRange(0.0, 1.0)
        self.sam2_pred_iou.setSingleStep(0.01)
        self.sam2_pred_iou.setDecimals(2)
        self.sam2_pred_iou.setValue(self._original.sam2_pred_iou_threshold)
        self.sam2_stability = QDoubleSpinBox()
        self.sam2_stability.setRange(0.0, 1.0)
        self.sam2_stability.setSingleStep(0.01)
        self.sam2_stability.setDecimals(2)
        self.sam2_stability.setValue(self._original.sam2_stability_threshold)
        self.sam2_minimum_area = QSpinBox()
        self.sam2_minimum_area.setRange(1, 65536)
        self.sam2_minimum_area.setValue(self._original.sam2_minimum_area)
        self.sam2_minimum_area.setSuffix(" px")
        self.sam2_maximum_masks = QSpinBox()
        self.sam2_maximum_masks.setRange(16, 2048)
        self.sam2_maximum_masks.setValue(self._original.sam2_maximum_masks)

        form.addRow("运行时", runtime_label)
        form.addRow("点阵边长", self.sam2_points_per_crop)
        form.addRow("单批提示点", self.sam2_points_per_batch)
        form.addRow("多裁剪层数", self.sam2_crop_layers)
        form.addRow("预测 IoU 阈值", self.sam2_pred_iou)
        form.addRow("稳定度阈值", self.sam2_stability)
        form.addRow("最小掩码面积", self.sam2_minimum_area)
        form.addRow("原始掩码上限", self.sam2_maximum_masks)
        note = QLabel(
            "全量与混合模式使用官方 facebook/sam2.1-hiera-large。"
            "降低两个阈值可提高召回率，但会增加碎片和重复候选。"
        )
        note.setWordWrap(True)
        form.addRow("", note)
        return page

    def _browse(self, edit: QLineEdit) -> None:
        selected = QFileDialog.getExistingDirectory(self, "选择目录", edit.text())
        if selected:
            edit.setText(selected)
            if edit is self.model_root:
                self.refresh_models()

    def refresh_models(self) -> None:
        if not hasattr(self, "model_table"):
            return
        registry = ModelRegistry(Path(self.model_root.text()))
        report = registry.report()
        self.model_table.setRowCount(len(report))
        for row, entry in enumerate(report):
            role = QTableWidgetItem(str(entry["label"]))
            role.setData(Qt.ItemDataRole.UserRole, str(entry["role"]))
            status = QTableWidgetItem("可用" if entry["available"] else "缺失")
            required = QTableWidgetItem("是" if entry["required"] else "可选")
            path = QTableWidgetItem(str(entry["path"] or "—"))
            for column, item in enumerate((role, status, required, path)):
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.model_table.setItem(row, column, item)

    def download_selected(self) -> None:
        row = self.model_table.currentRow()
        if row < 0:
            QMessageBox.information(self, "模型管理", "请先选中一个缺失模型。")
            return
        role = self.model_table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        manager = ModelDownloadManager(Path(self.model_root.text()))
        if role == "sam31":
            QMessageBox.information(
                self,
                "SAM 3.1 许可",
                "SAM 3.1 权重需要你按官方仓库说明完成许可授权后，放入 checkpoints 目录。",
            )
            return
        if not manager.downloadable(role):
            QMessageBox.information(self, "模型管理", "此模型没有内置下载来源，请按项目说明手动安装。")
            return
        entry = manager.entry(role)
        source = f"Hugging Face：{entry['repoId']}"
        if entry.get("filename"):
            source += f" / {entry['filename']}"
        license_text = str(entry.get("license", "请查看来源页面"))
        size = str(entry.get("size", "以来源页面为准"))
        answer = QMessageBox.question(
            self,
            "确认下载",
            f"模型：{entry['label']}\n来源：{source}\n许可：{license_text}\n大小：{size}\n\n下载到当前模型根目录？",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.setEnabled(False)
            path = manager.download(role)
            QMessageBox.information(self, "模型管理", f"已安装到：\n{path}")
        except Exception as error:
            QMessageBox.critical(self, "下载失败", str(error))
        finally:
            self.setEnabled(True)
            self.refresh_models()

    def settings(self) -> AppSettings:
        return self._original.model_copy(
            update={
                "comfy_root": self.comfy_root.text().strip(),
                "model_root": self.model_root.text().strip(),
                "comfy_url": self.comfy_url.text().strip(),
                "comfy_remote": self.comfy_remote.isChecked(),
                "comfy_api_key": self.comfy_key.text(),
                "auto_start_comfy": self.auto_start.isChecked(),
                "analysis_timeout_seconds": self.timeout.value(),
                "autosave_seconds": self.autosave.value(),
                "max_auto_components": self.max_components.value(),
                "analysis_candidate_mode": str(self.candidate_mode.currentData()),
                "sam2_points_per_crop": self.sam2_points_per_crop.value(),
                "sam2_points_per_batch": self.sam2_points_per_batch.value(),
                "sam2_crop_layers": self.sam2_crop_layers.value(),
                "sam2_pred_iou_threshold": self.sam2_pred_iou.value(),
                "sam2_stability_threshold": self.sam2_stability.value(),
                "sam2_minimum_area": self.sam2_minimum_area.value(),
                "sam2_maximum_masks": self.sam2_maximum_masks.value(),
            }
        )
