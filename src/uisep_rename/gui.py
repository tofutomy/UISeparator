"""简易 GUI：选择目录、预览识别结果、确认后批量重命名，支持按日志撤销。"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from uisep_rename.core import RenameOp, apply_renames, plan_renames, rollback, scan_images
from uisep_rename.vlm import IdentifyResult, ImageIdentifier


class IdentifyWorker(QThread):
    progress = Signal(str, float)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, identifier: ImageIdentifier, images: list[Path]) -> None:
        super().__init__()
        self._identifier = identifier
        self._images = images

    def run(self) -> None:
        try:
            result = self._identifier.identify(
                self._images,
                progress=lambda text, ratio: self.progress.emit(text, ratio or 0.0),
            )
        except Exception as error:  # 模型启动等致命错误统一上报
            self.failed.emit(str(error))
            return
        self.succeeded.emit(result)


class RenameWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("批量图片识别重命名")
        self.resize(760, 520)
        self._worker: IdentifyWorker | None = None
        self._ops: list[RenameOp] = []
        self._images: list[Path] = []

        self.root_edit = QLineEdit()
        self.root_edit.setReadOnly(True)
        browse_button = QPushButton("选择目录…")
        browse_button.clicked.connect(self._choose_root)
        self.recursive_check = QCheckBox("递归子目录")

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["原文件名", "新文件名", "状态"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        self.identify_button = QPushButton("开始识别")
        self.identify_button.clicked.connect(self._start_identify)
        self.apply_button = QPushButton("确认重命名")
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self._apply)
        undo_button = QPushButton("撤销重命名…")
        undo_button.clicked.connect(self._undo)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.status_label = QLabel("请选择图片目录。")

        top_row = QHBoxLayout()
        top_row.addWidget(self.root_edit, 1)
        top_row.addWidget(browse_button)
        top_row.addWidget(self.recursive_check)
        button_row = QHBoxLayout()
        button_row.addWidget(self.identify_button)
        button_row.addWidget(self.apply_button)
        button_row.addWidget(undo_button)
        button_row.addStretch(1)
        layout = QVBoxLayout()
        layout.addLayout(top_row)
        layout.addWidget(self.table, 1)
        layout.addLayout(button_row)
        layout.addWidget(self.progress)
        layout.addWidget(self.status_label)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def _choose_root(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "选择图片目录")
        if directory:
            self.root_edit.setText(directory)

    def _root(self) -> Path | None:
        text = self.root_edit.text().strip()
        return Path(text) if text else None

    def _start_identify(self) -> None:
        root = self._root()
        if root is None:
            QMessageBox.warning(self, "缺少目录", "请先选择图片目录。")
            return
        try:
            images = scan_images(root, self.recursive_check.isChecked())
        except NotADirectoryError as error:
            QMessageBox.warning(self, "目录无效", str(error))
            return
        if not images:
            QMessageBox.information(self, "没有图片", "目录中没有可处理的图片。")
            return
        self._ops = []
        self.apply_button.setEnabled(False)
        self.identify_button.setEnabled(False)
        self.table.setRowCount(len(images))
        for row, image in enumerate(images):
            self.table.setItem(row, 0, QTableWidgetItem(image.name))
            self.table.setItem(row, 1, QTableWidgetItem(""))
            self.table.setItem(row, 2, QTableWidgetItem("等待识别"))
        self._images = images
        self._worker = IdentifyWorker(ImageIdentifier(), images)
        self._worker.progress.connect(self._on_progress)
        self._worker.succeeded.connect(self._on_identified)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(lambda: self.identify_button.setEnabled(True))
        self._worker.start()

    def _on_progress(self, text: str, ratio: float) -> None:
        self.status_label.setText(text)
        self.progress.setValue(int(ratio * 100))

    def _on_identified(self, result: IdentifyResult) -> None:
        self._ops = plan_renames(result.proposals)
        targets = {op.source: op for op in self._ops}
        warnings = {warning.split("：", 1)[0] for warning in result.warnings}
        for row, image in enumerate(self._images):
            op = targets.get(image)
            self.table.item(row, 1).setText(op.target.name if op else image.name)
            if op:
                status = "待重命名"
            elif image.name in warnings:
                status = "识别失败，保留原名"
            else:
                status = "名称不变"
            self.table.item(row, 2).setText(status)
        self.apply_button.setEnabled(bool(self._ops))
        self.status_label.setText(f"识别完成，{len(self._ops)} 个文件待重命名。")

    def _on_failed(self, message: str) -> None:
        QMessageBox.critical(self, "识别失败", message)
        self.status_label.setText("识别失败。")

    def _apply(self) -> None:
        root = self._root()
        if root is None or not self._ops:
            return
        try:
            log_path = apply_renames(self._ops, root)
        except OSError as error:
            QMessageBox.critical(self, "重命名失败", str(error))
            return
        self._ops = []
        self.apply_button.setEnabled(False)
        QMessageBox.information(self, "完成", f"重命名完成。\n撤销日志：{log_path}")
        self.status_label.setText(f"重命名完成，日志：{log_path}")

    def _undo(self) -> None:
        root = self._root()
        start_dir = str(root) if root else ""
        log_name, _ = QFileDialog.getOpenFileName(
            self, "选择撤销日志", start_dir, "重命名日志 (rename-log-*.json)"
        )
        if not log_name:
            return
        try:
            count = rollback(Path(log_name))
        except (OSError, ValueError) as error:
            QMessageBox.critical(self, "回滚失败", str(error))
            return
        QMessageBox.information(self, "完成", f"已还原 {count} 个文件。")

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(5000)
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    window = RenameWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
