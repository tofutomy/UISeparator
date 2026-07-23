from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter


@dataclass(slots=True)
class FontMatch:
    family: str
    score: float


class FontMatcher:
    """Ranks installed Windows fonts by rendered glyph silhouette."""

    @staticmethod
    @lru_cache(maxsize=1)
    def families() -> tuple[str, ...]:
        return tuple(sorted(QFontDatabase.families(), key=str.casefold))

    @staticmethod
    def has_family(name: str) -> bool:
        return name.casefold() in {family.casefold() for family in FontMatcher.families()}

    @staticmethod
    def _render(text: str, family: str, size: int, canvas: tuple[int, int]) -> np.ndarray:
        width, height = canvas
        image = QImage(width, height, QImage.Format.Format_Grayscale8)
        image.fill(0)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setPen(QColor(255, 255, 255))
        painter.setFont(QFont(family, max(6, size)))
        painter.drawText(image.rect(), Qt.AlignmentFlag.AlignCenter, text)
        painter.end()
        stride = image.bytesPerLine()
        data = np.frombuffer(image.bits(), dtype=np.uint8, count=stride * height).reshape(height, stride)
        return data[:, :width].copy()

    def match(self, text: str, reference: Image.Image, size: int, limit: int = 8) -> list[FontMatch]:
        gray = np.asarray(reference.convert("L"), dtype=np.uint8)
        height, width = gray.shape
        if not text or width < 2 or height < 2:
            return []
        _, target = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        target = cv2.resize(target, (min(512, width), min(192, height)), interpolation=cv2.INTER_AREA)
        scored: list[FontMatch] = []
        for family in self.families():
            rendered = self._render(text, family, size, (target.shape[1], target.shape[0]))
            # Compare distance transforms to tolerate small OCR/baseline errors.
            a = cv2.distanceTransform(255 - target, cv2.DIST_L2, 3)
            b = cv2.distanceTransform(255 - rendered, cv2.DIST_L2, 3)
            error = float(np.mean(np.abs(a - b))) / max(target.shape)
            scored.append(FontMatch(family=family, score=max(0.0, 1.0 - error)))
        return sorted(scored, key=lambda item: item.score, reverse=True)[:limit]
