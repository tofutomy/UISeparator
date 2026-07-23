from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL.ImageQt import ImageQt
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)


class _PointImage(QLabel):
    pointClicked = Signal(float, float)

    def __init__(self, title: str, image: Image.Image) -> None:
        super().__init__()
        self.title = title
        self.image = image.convert("RGB")
        self.points: list[tuple[float, float]] = []
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 260)
        self.setStyleSheet("background:#11141b; border:1px solid #3c4352")
        self._draw()

    def _draw(self) -> None:
        preview = self.image.copy()
        qimage = ImageQt(preview)
        pixmap = QPixmap.fromImage(qimage.copy())
        pixmap = pixmap.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        painted = QPixmap(pixmap)
        painter = QPainter(painted)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale_x = pixmap.width() / self.image.width
        scale_y = pixmap.height() / self.image.height
        for index, (x, y) in enumerate(self.points, 1):
            px, py = x * scale_x, y * scale_y
            painter.setPen(QPen(Qt.GlobalColor.white, 2))
            painter.setBrush(Qt.GlobalColor.red)
            painter.drawEllipse(QPointF(px, py), 6, 6)
            painter.drawText(QPointF(px + 8, py - 8), str(index))
        painter.end()
        self.setPixmap(painted)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._draw()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self.pixmap():
            return
        pixmap = self.pixmap()
        left = (self.width() - pixmap.width()) / 2
        top = (self.height() - pixmap.height()) / 2
        x = (event.position().x() - left) * self.image.width / pixmap.width()
        y = (event.position().y() - top) * self.image.height / pixmap.height()
        if 0 <= x < self.image.width and 0 <= y < self.image.height:
            self.pointClicked.emit(x, y)

    def add_point(self, x: float, y: float) -> None:
        self.points.append((x, y))
        self._draw()

    def clear_points(self) -> None:
        self.points.clear()
        self._draw()


class AlignmentDialog(QDialog):
    """Four-or-more point manual homography alignment dialog."""

    def __init__(self, reference: Path, target: Path, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("手动配准参考图")
        self.resize(980, 680)
        with Image.open(reference) as opened:
            self.reference = opened.convert("RGBA")
        with Image.open(target) as opened:
            self.target = opened.convert("RGBA")
        self.reference_view = _PointImage("参考图", self.reference)
        self.target_view = _PointImage("主效果图", self.target)
        self.reference_view.pointClicked.connect(self._reference_point)
        self.target_view.pointClicked.connect(self._target_point)
        self._waiting_for = "reference"
        self.matrix: list[float] | None = None
        self.aligned: Image.Image | None = None

        layout = QVBoxLayout(self)
        instruction = QLabel(
            "依次在左侧参考图、右侧主图点击同一个位置。至少添加 4 对分散的控制点，然后确认。"
        )
        instruction.setWordWrap(True)
        layout.addWidget(instruction)
        images = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(QLabel("1. 参考图"))
        left.addWidget(self.reference_view, 1)
        right = QVBoxLayout()
        right.addWidget(QLabel("2. 主效果图"))
        right.addWidget(self.target_view, 1)
        images.addLayout(left, 1)
        images.addLayout(right, 1)
        layout.addLayout(images, 1)
        self.pairs = QListWidget()
        self.pairs.setMaximumHeight(110)
        layout.addWidget(self.pairs)
        row = QHBoxLayout()
        reset = QPushButton("清空控制点")
        reset.clicked.connect(self._reset)
        row.addWidget(reset)
        row.addStretch(1)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept_alignment)
        buttons.rejected.connect(self.reject)
        row.addWidget(buttons)
        layout.addLayout(row)

    def _reference_point(self, x: float, y: float) -> None:
        if self._waiting_for != "reference":
            QMessageBox.information(self, "控制点", "请先在右侧主图点击对应位置。")
            return
        self.reference_view.add_point(x, y)
        self._waiting_for = "target"

    def _target_point(self, x: float, y: float) -> None:
        if self._waiting_for != "target":
            QMessageBox.information(self, "控制点", "请先在左侧参考图选择一个位置。")
            return
        self.target_view.add_point(x, y)
        self._waiting_for = "reference"
        source = self.reference_view.points[-1]
        self.pairs.addItem(
            f"{len(self.target_view.points)}：参考 ({source[0]:.1f}, {source[1]:.1f}) → 主图 ({x:.1f}, {y:.1f})"
        )

    def _reset(self) -> None:
        self.reference_view.clear_points()
        self.target_view.clear_points()
        self.pairs.clear()
        self._waiting_for = "reference"

    def _accept_alignment(self) -> None:
        if self._waiting_for != "reference" or len(self.target_view.points) < 4:
            QMessageBox.information(self, "控制点不足", "请完成至少 4 对控制点。")
            return
        source = np.asarray(self.reference_view.points, dtype=np.float32)
        target = np.asarray(self.target_view.points, dtype=np.float32)
        matrix, _ = cv2.findHomography(source, target, cv2.RANSAC, 3.0)
        if matrix is None:
            QMessageBox.warning(self, "配准失败", "这些控制点无法计算稳定变换，请重新选择。")
            return
        rgba = cv2.cvtColor(np.asarray(self.reference), cv2.COLOR_RGBA2BGRA)
        warped = cv2.warpPerspective(rgba, matrix, self.target.size, flags=cv2.INTER_LANCZOS4)
        self.aligned = Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGRA2RGBA), mode="RGBA")
        self.matrix = matrix.flatten().tolist()
        self.accept()
