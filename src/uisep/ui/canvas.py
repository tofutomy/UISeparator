from __future__ import annotations

import os

from PIL import Image, ImageChops, ImageFilter
from PIL.ImageQt import ImageQt
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
)


def _make_selection_outline(mask: Image.Image, colour: QColor) -> Image.Image:
    """Draw a two-tone contour outside a mask so it stays visible on any artwork."""

    binary = mask.convert("L").point([0 if value <= 16 else 255 for value in range(256)])
    highlight_extent = binary.filter(ImageFilter.MaxFilter(7))
    shadow_extent = binary.filter(ImageFilter.MaxFilter(11))
    highlight_ring = ImageChops.subtract(highlight_extent, binary)
    shadow_ring = ImageChops.subtract(shadow_extent, highlight_extent)
    overlay = Image.new("RGBA", binary.size, (0, 0, 0, 0))
    shadow = Image.new("RGBA", binary.size, (18, 20, 28, 0))
    shadow.putalpha(shadow_ring.point([round(value * 0.92) for value in range(256)]))
    overlay.alpha_composite(shadow)
    highlight = Image.new("RGBA", binary.size, tuple(colour.getRgb()))
    highlight.putalpha(highlight_ring)
    overlay.alpha_composite(highlight)
    return overlay


class CanvasView(QGraphicsView):
    boxSelected = Signal(QRect)
    pointAdded = Signal(int, int, bool)
    brushStroke = Signal(object, bool, int)
    lassoSelected = Signal(object)
    elementClicked = Signal(int, int)
    promptRemoved = Signal(int, int, bool)
    cursorPosition = Signal(int, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor("#161922"))
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
            | QPainter.RenderHint.TextAntialiasing
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setMouseTracking(True)
        if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
            try:
                from PySide6.QtOpenGLWidgets import QOpenGLWidget

                self.setViewport(QOpenGLWidget())
                # QOpenGLWidget does not support QGraphicsView's partial
                # viewport update modes reliably during pixmap replacement.
                self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
            except (ImportError, RuntimeError):
                pass
        self._base_pixmap = QPixmap()
        self._mask_pixmap = QPixmap()
        self._base = QGraphicsPixmapItem()
        self._base.setZValue(0)
        self.scene().addItem(self._base)
        self._element_overlay_pixmap = QPixmap()
        self._element_overlay_image: Image.Image | None = None
        self._element_overlay = QGraphicsPixmapItem()
        self._element_overlay.setZValue(10)
        self._element_overlay.hide()
        self.scene().addItem(self._element_overlay)
        self._mask = QGraphicsPixmapItem()
        self._mask.setZValue(20)
        self._mask.setOpacity(0.62)
        self.scene().addItem(self._mask)
        self._rubber = QGraphicsRectItem()
        self._rubber.setPen(QPen(QColor("#62c6ff"), 1.5, Qt.PenStyle.DashLine))
        self._rubber.setBrush(QColor(80, 180, 255, 35))
        self._rubber.setZValue(30)
        self._rubber.hide()
        self.scene().addItem(self._rubber)
        self._lasso_item = QGraphicsPathItem()
        self._lasso_item.setPen(QPen(QColor("#62c6ff"), 1.5, Qt.PenStyle.DashLine))
        self._lasso_item.setBrush(QColor(80, 180, 255, 28))
        self._lasso_item.setZValue(30)
        self._lasso_item.hide()
        self.scene().addItem(self._lasso_item)
        self._brush_preview = QGraphicsEllipseItem()
        self._brush_preview.setZValue(50)
        self._brush_preview.hide()
        self.scene().addItem(self._brush_preview)
        self._tool = "pan"
        self._origin: QPointF | None = None
        self._stroke: list[tuple[int, int]] = []
        self._points: list[tuple[QGraphicsEllipseItem, int, int, bool]] = []
        self.brush_size = 24
        self._brush_preview_center: QPointF | None = None
        self._image_size = (0, 0)

    @property
    def tool(self) -> str:
        return self._tool

    @property
    def element_overlay_visible(self) -> bool:
        return self._element_overlay_image is not None

    def set_tool(self, tool: str) -> None:
        self._tool = tool
        self.setDragMode(
            QGraphicsView.DragMode.ScrollHandDrag if tool == "pan" else QGraphicsView.DragMode.NoDrag
        )
        self._update_cursor()
        self._update_brush_preview()

    def set_brush_size(self, size: int) -> None:
        self.brush_size = max(1, min(256, int(size)))
        self._update_brush_preview()

    def _update_brush_preview(self, point: QPointF | None = None) -> None:
        if point is not None:
            self._brush_preview_center = point if self._inside(point) else None
        center = self._brush_preview_center
        if (
            center is None
            or self._tool not in {"brush", "eraser"}
            or self.element_overlay_visible
            or not self._inside(center)
        ):
            self._brush_preview.hide()
            return
        radius = self.brush_size / 2
        self._brush_preview.setRect(center.x() - radius, center.y() - radius, self.brush_size, self.brush_size)
        pen = QPen(QColor("#62c6ff") if self._tool == "brush" else QColor("#ff6b6e"), 1.5)
        pen.setCosmetic(True)
        self._brush_preview.setPen(pen)
        self._brush_preview.show()

    def _update_cursor(self) -> None:
        if self.element_overlay_visible:
            cursor = Qt.CursorShape.PointingHandCursor
        else:
            cursor = Qt.CursorShape.OpenHandCursor if self._tool == "pan" else Qt.CursorShape.CrossCursor
        self.viewport().setCursor(cursor)

    def set_image(self, image: Image.Image, *, fit: bool = False) -> None:
        rgba = image.convert("RGBA")
        self._image_size = rgba.size
        qimage = ImageQt(rgba)
        self._base_pixmap = QPixmap.fromImage(qimage.copy())
        self._base.setPixmap(self._base_pixmap)
        self.scene().setSceneRect(QRectF(0, 0, rgba.width, rgba.height))
        if fit:
            self.fit_image()

    def set_mask(
        self,
        mask: Image.Image | None,
        colour: QColor | None = None,
        *,
        outline: bool = False,
    ) -> None:
        if mask is None:
            self._mask_pixmap = QPixmap()
            self._mask.setPixmap(self._mask_pixmap)
            return
        colour = colour or QColor(36, 180, 255, 180)
        alpha = mask.convert("L")
        if outline:
            overlay = _make_selection_outline(alpha, colour)
        else:
            overlay = Image.new("RGBA", alpha.size, tuple(colour.getRgb()))
            overlay.putalpha(alpha)
        qimage = ImageQt(overlay)
        self._mask_pixmap = QPixmap.fromImage(qimage.copy())
        self._mask.setPixmap(self._mask_pixmap)
        self._mask.setOpacity(1.0 if outline else 0.62)

    def set_element_overlay(self, image: Image.Image | None) -> None:
        if image is None:
            self._element_overlay_image = None
            self._element_overlay_pixmap = QPixmap()
            self._element_overlay.setPixmap(self._element_overlay_pixmap)
            self._element_overlay.hide()
            self._update_cursor()
            self._update_brush_preview()
            return
        if image is not self._element_overlay_image:
            rgba = image.convert("RGBA")
            qimage = ImageQt(rgba)
            self._element_overlay_pixmap = QPixmap.fromImage(qimage.copy())
            self._element_overlay.setPixmap(self._element_overlay_pixmap)
            self._element_overlay_image = image
        self._element_overlay.show()
        self._update_cursor()
        self._update_brush_preview()

    def fit_image(self) -> None:
        if self._image_size[0] > 0:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def reset_zoom(self) -> None:
        self.resetTransform()

    def clear_prompts(self) -> None:
        for point, _x, _y, _positive in self._points:
            self.scene().removeItem(point)
        self._points.clear()
        self._origin = None
        self._stroke.clear()
        self._rubber.hide()
        self._lasso_item.hide()

    def _remove_nearest_prompt(self, event: QMouseEvent) -> bool:
        nearest_index = -1
        nearest_distance = 18.0**2
        click = event.position()
        for index, (_marker, x, y, _positive) in enumerate(self._points):
            position = self.mapFromScene(QPointF(x, y))
            distance = (position.x() - click.x()) ** 2 + (position.y() - click.y()) ** 2
            if distance <= nearest_distance:
                nearest_index = index
                nearest_distance = distance
        if nearest_index < 0:
            return False
        marker, x, y, positive = self._points.pop(nearest_index)
        self.scene().removeItem(marker)
        self.promptRemoved.emit(x, y, positive)
        return True

    def _inside(self, point: QPointF) -> bool:
        return 0 <= point.x() < self._image_size[0] and 0 <= point.y() < self._image_size[1]

    def _scene_point(self, event: QMouseEvent) -> QPointF:
        return self.mapToScene(event.position().toPoint())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        point = self._scene_point(event)
        if event.button() == Qt.MouseButton.MiddleButton:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            synthetic = QMouseEvent(
                event.type(),
                event.position(),
                event.globalPosition(),
                Qt.MouseButton.LeftButton,
                event.buttons(),
                event.modifiers(),
            )
            super().mousePressEvent(synthetic)
            return
        if event.button() == Qt.MouseButton.RightButton and self._inside(point):
            if self._remove_nearest_prompt(event):
                event.accept()
                return
        if event.button() != Qt.MouseButton.LeftButton or not self._inside(point):
            super().mousePressEvent(event)
            return
        if self.element_overlay_visible:
            self.elementClicked.emit(round(point.x()), round(point.y()))
            event.accept()
            return
        if self._tool == "box":
            self._origin = point
            self._rubber.setRect(QRectF(point, point))
            self._rubber.show()
            event.accept()
            return
        if self._tool == "lasso":
            self._stroke = [(round(point.x()), round(point.y()))]
            path = QPainterPath(point)
            self._lasso_item.setPath(path)
            self._lasso_item.show()
            event.accept()
            return
        if self._tool in {"positive", "negative"}:
            positive = self._tool == "positive"
            colour = QColor("#59e37b") if positive else QColor("#ff5b6e")
            marker = QGraphicsEllipseItem(point.x() - 5, point.y() - 5, 10, 10)
            marker.setBrush(colour)
            marker.setPen(QPen(QColor("white"), 1))
            marker.setZValue(40)
            self.scene().addItem(marker)
            x, y = round(point.x()), round(point.y())
            self._points.append((marker, x, y, positive))
            self.pointAdded.emit(x, y, positive)
            event.accept()
            return
        if self._tool in {"brush", "eraser"}:
            self._stroke = [(round(point.x()), round(point.y()))]
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        point = self._scene_point(event)
        self._update_brush_preview(point)
        if self._inside(point):
            self.cursorPosition.emit(round(point.x()), round(point.y()))
        if self._origin is not None and self._tool == "box":
            self._rubber.setRect(QRectF(self._origin, point).normalized())
            event.accept()
            return
        if self._stroke and self._tool == "lasso" and self._inside(point):
            position = (round(point.x()), round(point.y()))
            if position != self._stroke[-1]:
                self._stroke.append(position)
                path = self._lasso_item.path()
                path.lineTo(point)
                self._lasso_item.setPath(path)
            event.accept()
            return
        if self._stroke and self._tool in {"brush", "eraser"} and self._inside(point):
            position = (round(point.x()), round(point.y()))
            if position != self._stroke[-1]:
                self._stroke.append(position)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self._brush_preview_center = None
        self._brush_preview.hide()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            super().mouseReleaseEvent(event)
            self.set_tool(self._tool)
            return
        if event.button() == Qt.MouseButton.LeftButton and self._origin is not None:
            rect = (
                self._rubber.rect()
                .toAlignedRect()
                .intersected(QRect(0, 0, self._image_size[0], self._image_size[1]))
            )
            self._origin = None
            if rect.width() > 1 and rect.height() > 1:
                self.boxSelected.emit(rect)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._stroke:
            stroke, self._stroke = self._stroke, []
            if self._tool == "lasso":
                self._lasso_item.hide()
                if len(stroke) >= 3:
                    self.lassoSelected.emit(stroke)
            else:
                self.brushStroke.emit(stroke, self._tool == "eraser", self.brush_size)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        factor = 1.18 if event.angleDelta().y() > 0 else 1 / 1.18
        current = self.transform().m11()
        if 0.03 <= current * factor <= 32:
            self.scale(factor, factor)
        event.accept()
