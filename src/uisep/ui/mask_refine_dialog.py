from __future__ import annotations

from PIL import Image, ImageDraw
from PIL.ImageQt import ImageQt
from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QMouseEvent, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
)


class ColorSampleLabel(QLabel):
    point_selected = Signal(int, int)
    zoom_requested = Signal(int)
    pan_requested = Signal(int, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip("点击图像内当前掩码区域，选取要从 Mask 中裁去的颜色")
        self._source: Image.Image | None = None
        self._mask: Image.Image | None = None
        self._sample_point: tuple[int, int] | None = None
        self._zoom_factor = 1.0
        self._pan_global_position: QPoint | None = None

    @property
    def zoom_factor(self) -> float:
        return self._zoom_factor

    def set_images(self, source: Image.Image, mask: Image.Image) -> None:
        self._source = source.convert("RGB").copy()
        self._mask = mask.convert("L").resize(self._source.size).copy()
        self._refresh_pixmap()

    def set_mask_preview(self, mask: Image.Image) -> None:
        if self._source is None:
            return
        self._mask = mask.convert("L").resize(self._source.size).copy()
        self._refresh_pixmap()

    def set_sample_point(self, point: tuple[int, int] | None) -> None:
        self._sample_point = point
        self._refresh_pixmap()

    def set_zoom_factor(self, factor: float) -> None:
        self._zoom_factor = max(0.05, min(4.0, float(factor)))
        self._refresh_pixmap()

    def _refresh_pixmap(self) -> None:
        if self._source is None:
            self.clear()
            return
        mask = self._mask if self._mask is not None else Image.new("L", self._source.size, 255)
        dimmed = Image.new("RGB", self._source.size, (22, 25, 34))
        preview = Image.composite(self._source, dimmed, mask).convert("RGBA")
        if self._sample_point is not None:
            x, y = self._sample_point
            radius = max(4, min(self._source.size) // 80)
            draw = ImageDraw.Draw(preview)
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                outline=(255, 255, 255, 255),
                width=max(1, radius // 3),
            )
            draw.line(
                (x - radius * 2, y, x + radius * 2, y),
                fill=(255, 92, 110, 255),
                width=max(1, radius // 3),
            )
            draw.line(
                (x, y - radius * 2, x, y + radius * 2),
                fill=(255, 92, 110, 255),
                width=max(1, radius // 3),
            )
        pixmap = QPixmap.fromImage(ImageQt(preview).copy())
        width = max(1, round(self._source.width * self._zoom_factor))
        height = max(1, round(self._source.height * self._zoom_factor))
        scaled = pixmap.scaled(
            width,
            height,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setFixedSize(scaled.size())
        self.setPixmap(scaled)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton and self._source is not None:
            self._pan_global_position = event.globalPosition().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        pixmap = self.pixmap()
        if (
            event.button() != Qt.MouseButton.LeftButton
            or self._source is None
            or pixmap is None
            or pixmap.isNull()
        ):
            super().mousePressEvent(event)
            return
        position = event.position()
        if not (
            0 <= position.x() < pixmap.width()
            and 0 <= position.y() < pixmap.height()
        ):
            return
        x = int(position.x() * self._source.width / pixmap.width())
        y = int(position.y() * self._source.height / pixmap.height())
        self.point_selected.emit(
            max(0, min(x, self._source.width - 1)),
            max(0, min(y, self._source.height - 1)),
        )

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pan_global_position is not None:
            current = event.globalPosition().toPoint()
            delta = current - self._pan_global_position
            self._pan_global_position = current
            self.pan_requested.emit(delta.x(), delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton and self._pan_global_position is not None:
            self._pan_global_position = None
            self.setCursor(Qt.CursorShape.CrossCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom_requested.emit(1 if event.angleDelta().y() > 0 else -1)
            event.accept()
            return
        super().wheelEvent(event)


class MaskRefineDialog(QDialog):
    values_changed = Signal(int, float, float)
    color_settings_changed = Signal()

    def __init__(
        self,
        parent=None,
        *,
        source: Image.Image | None = None,
        mask: Image.Image | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("掩码精修")
        self.setMinimumSize(760, 600)
        self.resize(980, 760)
        self._source = source.convert("RGB").copy() if source is not None else None
        self._original_mask = (
            mask.convert("L").resize(self._source.size).copy()
            if mask is not None and self._source is not None
            else None
        )
        self._sample_point: tuple[int, int] | None = None

        layout = QVBoxLayout(self)
        note = QLabel(
            "点击预览取样；使用缩放按钮或 Ctrl+滚轮放大图片，中键拖动平移。"
            "调整结果会实时显示，确认后作为一次操作写入撤销记录。"
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        zoom_controls = QHBoxLayout()
        zoom_controls.addWidget(QLabel("取样预览"))
        zoom_controls.addStretch(1)
        self.zoom_out_button = QPushButton("−")
        self.zoom_in_button = QPushButton("+")
        self.focus_preview_button = QPushButton("聚焦图层")
        self.fit_preview_button = QPushButton("适合窗口")
        self.actual_size_button = QPushButton("100%")
        self.zoom_value = QLabel("100%")
        for button in (
            self.zoom_out_button,
            self.zoom_in_button,
            self.focus_preview_button,
            self.fit_preview_button,
            self.actual_size_button,
        ):
            zoom_controls.addWidget(button)
        zoom_controls.addWidget(self.zoom_value)
        layout.addLayout(zoom_controls)

        self.sample_scroll = QScrollArea()
        self.sample_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sample_scroll.setWidgetResizable(False)
        self.sample_scroll.setMinimumHeight(360)
        self.sample_preview = ColorSampleLabel()
        if self._source is not None and self._original_mask is not None:
            self.sample_preview.set_images(self._source, self._original_mask)
        else:
            self.sample_preview.setText("打开图层后可在此处点击取样颜色")
            self.sample_preview.setEnabled(False)
        self.sample_preview.point_selected.connect(self._set_sample_coordinates)
        self.sample_preview.zoom_requested.connect(self._adjust_zoom)
        self.sample_preview.pan_requested.connect(self._pan_preview)
        self.sample_scroll.setWidget(self.sample_preview)
        layout.addWidget(self.sample_scroll, 1)

        controls = QGridLayout()
        self.expand_slider = QSlider(Qt.Orientation.Horizontal)
        self.expand_slider.setRange(-128, 128)
        self.expand_slider.setValue(0)
        self.expand_slider.setSingleStep(1)
        self.expand_slider.setPageStep(8)
        self.expand_slider.setTickInterval(16)
        self.expand_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.expand_value = QLabel("0 px")
        self.expand_value.setMinimumWidth(62)
        self.expand_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.feather_slider = QSlider(Qt.Orientation.Horizontal)
        self.feather_slider.setRange(0, 640)
        self.feather_slider.setValue(0)
        self.feather_slider.setSingleStep(5)
        self.feather_slider.setPageStep(20)
        self.feather_slider.setTickInterval(80)
        self.feather_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.feather_value = QLabel("0.0 px")
        self.feather_value.setMinimumWidth(62)
        self.feather_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.alpha_cutoff_slider = QSlider(Qt.Orientation.Horizontal)
        self.alpha_cutoff_slider.setRange(0, 100)
        self.alpha_cutoff_slider.setValue(0)
        self.alpha_cutoff_slider.setSingleStep(1)
        self.alpha_cutoff_slider.setPageStep(5)
        self.alpha_cutoff_slider.setTickInterval(10)
        self.alpha_cutoff_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.alpha_cutoff_value = QLabel("0%")
        self.alpha_cutoff_value.setMinimumWidth(62)
        self.alpha_cutoff_value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )

        self.color_tolerance_slider = QSlider(Qt.Orientation.Horizontal)
        self.color_tolerance_slider.setRange(0, 255)
        self.color_tolerance_slider.setValue(24)
        self.color_tolerance_slider.setSingleStep(1)
        self.color_tolerance_slider.setPageStep(8)
        self.color_tolerance_slider.setTickInterval(32)
        self.color_tolerance_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.color_tolerance_value = QLabel("24")
        self.color_tolerance_value.setMinimumWidth(62)
        self.color_tolerance_value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )

        self.color_mode_combo = QComboBox()
        self.color_mode_combo.addItem("裁去联通区域", True)
        self.color_mode_combo.addItem("裁去全部相似颜色（不联通）", False)
        self.sample_color_value = QLabel("未取样")
        self.sample_color_value.setMinimumWidth(120)
        self.clear_sample_button = QPushButton("清除取样")
        self.clear_sample_button.setEnabled(False)

        controls.addWidget(QLabel("扩缩"), 0, 0)
        controls.addWidget(self.expand_slider, 0, 1)
        controls.addWidget(self.expand_value, 0, 2)
        controls.addWidget(QLabel("羽化"), 1, 0)
        controls.addWidget(self.feather_slider, 1, 1)
        controls.addWidget(self.feather_value, 1, 2)
        controls.addWidget(QLabel("Alpha 裁切"), 2, 0)
        controls.addWidget(self.alpha_cutoff_slider, 2, 1)
        controls.addWidget(self.alpha_cutoff_value, 2, 2)
        controls.addWidget(QLabel("颜色容差"), 3, 0)
        controls.addWidget(self.color_tolerance_slider, 3, 1)
        controls.addWidget(self.color_tolerance_value, 3, 2)
        controls.addWidget(QLabel("颜色区域"), 4, 0)
        controls.addWidget(self.color_mode_combo, 4, 1)
        controls.addWidget(self.sample_color_value, 4, 2)
        controls.addWidget(self.clear_sample_button, 5, 2)
        layout.addLayout(controls)

        hint = QLabel(
            "点击上方图像选取要裁去的颜色。联通区域只裁去取样点所在色块；不联通模式"
            "裁去全部相似颜色；颜色容差仅比较 RGB，不计算 Alpha。"
            "Alpha 裁切：低于阈值的像素变为透明；"
            "扩缩：正数向外扩张，负数向内收缩；羽化：柔化透明边缘。"
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.expand_slider.valueChanged.connect(self._emit_values)
        self.feather_slider.valueChanged.connect(self._emit_values)
        self.alpha_cutoff_slider.valueChanged.connect(self._emit_values)
        self.color_tolerance_slider.valueChanged.connect(self._emit_color_settings)
        self.color_mode_combo.currentIndexChanged.connect(self._emit_color_settings)
        self.clear_sample_button.clicked.connect(self.clear_color_sample)
        self.zoom_out_button.clicked.connect(lambda _checked=False: self._adjust_zoom(-1))
        self.zoom_in_button.clicked.connect(lambda _checked=False: self._adjust_zoom(1))
        self.focus_preview_button.clicked.connect(self.focus_mask_content)
        self.fit_preview_button.clicked.connect(self.fit_sample_preview)
        self.actual_size_button.clicked.connect(lambda _checked=False: self._set_zoom(1.0))
        QTimer.singleShot(0, self.focus_mask_content)

    @property
    def expand(self) -> int:
        return self.expand_slider.value()

    @property
    def feather(self) -> float:
        return self.feather_slider.value() / 10.0

    @property
    def alpha_cutoff(self) -> float:
        return self.alpha_cutoff_slider.value() / 100.0

    def values(self) -> tuple[int, float, float]:
        return self.expand, self.feather, self.alpha_cutoff

    def color_values(self) -> tuple[tuple[int, int] | None, int, bool]:
        return (
            self._sample_point,
            self.color_tolerance_slider.value(),
            bool(self.color_mode_combo.currentData()),
        )

    def set_color_sample(self, point: tuple[int, int] | None) -> None:
        if point is None:
            self.clear_color_sample()
            return
        self._set_sample_coordinates(*point)

    def set_mask_preview(self, mask: Image.Image) -> None:
        self.sample_preview.set_mask_preview(mask)

    def fit_sample_preview(self) -> None:
        if self._source is None:
            return
        viewport = self.sample_scroll.viewport().size()
        factor = min(
            max(1, viewport.width() - 8) / self._source.width,
            max(1, viewport.height() - 8) / self._source.height,
        )
        self._set_zoom(factor)
        QTimer.singleShot(
            0,
            lambda: self._center_on_image_point(
                self._source.width / 2,
                self._source.height / 2,
            ),
        )

    def focus_mask_content(self) -> None:
        if self._source is None or self._original_mask is None:
            return
        bounds = self._original_mask.getbbox()
        if bounds is None:
            self.fit_sample_preview()
            return
        left, top, right, bottom = bounds
        viewport = self.sample_scroll.viewport().size()
        factor = min(
            max(1, viewport.width() - 48) / max(1, right - left),
            max(1, viewport.height() - 48) / max(1, bottom - top),
        )
        self._set_zoom(factor)
        QTimer.singleShot(
            0,
            lambda: self._center_on_image_point(
                (left + right) / 2,
                (top + bottom) / 2,
            ),
        )

    def _adjust_zoom(self, direction: int) -> None:
        factor = self.sample_preview.zoom_factor * (1.25 if direction > 0 else 0.8)
        self._set_zoom(factor)

    def _set_zoom(self, factor: float) -> None:
        self.sample_preview.set_zoom_factor(factor)
        self.zoom_value.setText(f"{self.sample_preview.zoom_factor:.0%}")

    def _center_on_image_point(self, x: float, y: float) -> None:
        factor = self.sample_preview.zoom_factor
        horizontal = self.sample_scroll.horizontalScrollBar()
        vertical = self.sample_scroll.verticalScrollBar()
        horizontal.setValue(round(x * factor - self.sample_scroll.viewport().width() / 2))
        vertical.setValue(round(y * factor - self.sample_scroll.viewport().height() / 2))

    def _pan_preview(self, delta_x: int, delta_y: int) -> None:
        horizontal = self.sample_scroll.horizontalScrollBar()
        vertical = self.sample_scroll.verticalScrollBar()
        horizontal.setValue(horizontal.value() - delta_x)
        vertical.setValue(vertical.value() - delta_y)

    def clear_color_sample(self) -> None:
        self._sample_point = None
        self.sample_preview.set_sample_point(None)
        self.sample_color_value.setText("未取样")
        self.sample_color_value.setStyleSheet("")
        self.clear_sample_button.setEnabled(False)
        self.color_settings_changed.emit()

    def _set_sample_coordinates(self, x: int, y: int) -> None:
        if self._source is None or self._original_mask is None:
            return
        x = max(0, min(int(x), self._source.width - 1))
        y = max(0, min(int(y), self._source.height - 1))
        if self._original_mask.getpixel((x, y)) == 0:
            self.sample_color_value.setText("请在掩码内取样")
            return
        self._sample_point = (x, y)
        self.sample_preview.set_sample_point(self._sample_point)
        red, green, blue = self._source.getpixel(self._sample_point)
        self.sample_color_value.setText(f"RGB {red}, {green}, {blue}")
        text = "#111111" if red * 299 + green * 587 + blue * 114 > 150000 else "#ffffff"
        self.sample_color_value.setStyleSheet(
            f"background: rgb({red}, {green}, {blue}); color: {text}; padding: 3px;"
        )
        self.clear_sample_button.setEnabled(True)
        self.color_settings_changed.emit()

    def _emit_color_settings(self, _value: int) -> None:
        self.color_tolerance_value.setText(str(self.color_tolerance_slider.value()))
        self.color_settings_changed.emit()

    def _emit_values(self, _value: int) -> None:
        expand = self.expand
        feather = self.feather
        alpha_cutoff = self.alpha_cutoff
        self.expand_value.setText(f"{expand:+d} px" if expand else "0 px")
        self.feather_value.setText(f"{feather:.1f} px")
        self.alpha_cutoff_value.setText(f"{alpha_cutoff:.0%}")
        self.values_changed.emit(expand, feather, alpha_cutoff)
