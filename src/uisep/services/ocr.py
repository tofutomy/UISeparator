from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from uisep.domain.models import Bounds


@dataclass(slots=True)
class OCRText:
    text: str
    polygon: list[tuple[float, float]]
    confidence: float
    language: str = "unknown"

    @property
    def bounds(self) -> Bounds:
        if not self.polygon:
            return Bounds(x=0, y=0, width=1, height=1)
        xs = [point[0] for point in self.polygon]
        ys = [point[1] for point in self.polygon]
        left, top = int(max(0, min(xs))), int(max(0, min(ys)))
        right, bottom = int(max(xs) + 0.999), int(max(ys) + 0.999)
        return Bounds(x=left, y=top, width=max(1, right - left), height=max(1, bottom - top))


@dataclass(slots=True)
class OCRReport:
    texts: list[OCRText] = field(default_factory=list)
    engine: str = "unavailable"
    warnings: list[str] = field(default_factory=list)


def _language(text: str) -> str:
    has_cjk = any("\u3400" <= char <= "\u9fff" for char in text)
    has_latin = any(char.isascii() and char.isalpha() for char in text)
    if has_cjk and has_latin:
        return "mixed"
    if has_cjk:
        return "zh"
    if has_latin:
        return "en"
    return "unknown"


def _points(value: Any) -> list[tuple[float, float]]:
    try:
        array = np.asarray(value, dtype=np.float32).reshape(-1, 2)
    except (TypeError, ValueError):
        return []
    return [(float(x), float(y)) for x, y in array]


class OCRService:
    """Lazy PP-OCRv6 adapter that never downloads weights implicitly.

    PaddleOCR changed its public result shape between v2 and v3.  The adapter
    accepts both so a portable package can use the version already installed in
    the selected ComfyUI/Python environment.
    """

    def __init__(self, model_root: Path | None = None) -> None:
        self.model_root = model_root.resolve() if model_root else None
        self._engine: object | None = None
        self._availability_error = ""

    @property
    def available(self) -> bool:
        try:
            import paddleocr  # noqa: F401

            self._availability_error = ""
            return True
        except Exception as error:
            # Some frozen-package importers fail with AttributeError rather
            # than ImportError. OCR is optional and must never abort analysis.
            self._availability_error = str(error)
            return False

    @property
    def models_ready(self) -> bool:
        if self.model_root is None:
            return True
        return (self.model_root / "detection").exists() and (self.model_root / "recognition").exists()

    def _create_engine(self) -> object:
        from paddleocr import PaddleOCR

        kwargs: dict[str, Any] = {
            "lang": "ch",
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "text_detection_model_name": "PP-OCRv6_medium_det",
            "text_recognition_model_name": "PP-OCRv6_medium_rec",
            # Paddle 3.3 currently raises an unimplemented PIR attribute error
            # for this model pair in the oneDNN executor on Windows.
            "enable_mkldnn": False,
        }
        if self.model_root:
            detection = self.model_root / "detection"
            recognition = self.model_root / "recognition"
            if detection.exists():
                kwargs["text_detection_model_dir"] = str(detection)
            if recognition.exists():
                kwargs["text_recognition_model_dir"] = str(recognition)
        try:
            return PaddleOCR(**kwargs)
        except TypeError:
            # PaddleOCR 2.x names and switches.
            legacy: dict[str, Any] = {
                "lang": "ch",
                "use_angle_cls": False,
                "show_log": False,
                "enable_mkldnn": False,
            }
            if self.model_root:
                if (self.model_root / "detection").exists():
                    legacy["det_model_dir"] = str(self.model_root / "detection")
                if (self.model_root / "recognition").exists():
                    legacy["rec_model_dir"] = str(self.model_root / "recognition")
            return PaddleOCR(**legacy)

    def recognize(self, image: Path) -> OCRReport:
        if not self.models_ready:
            return OCRReport(warnings=["缺少 PP-OCRv6 检测/识别权重；请在模型管理器确认下载"])
        if not self.available:
            detail = f"：{self._availability_error}" if self._availability_error else ""
            return OCRReport(warnings=[f"PaddleOCR 运行库不可用，已跳过文字识别{detail}"])
        try:
            if self._engine is None:
                self._engine = self._create_engine()
            if hasattr(self._engine, "predict"):
                results = self._engine.predict(str(image))  # type: ignore[attr-defined]
            else:
                results = self._engine.ocr(str(image), cls=False)  # type: ignore[attr-defined]
            texts = list(self._parse(results))
            return OCRReport(texts=texts, engine="PP-OCRv6")
        except Exception as error:
            return OCRReport(engine="PP-OCRv6", warnings=[f"OCR 执行失败：{error}"])

    def _parse(self, results: Any) -> Iterable[OCRText]:
        if results is None:
            return
        for item in results:
            payload = item
            if hasattr(item, "json"):
                payload = item.json
                if callable(payload):
                    payload = payload()
            if isinstance(payload, dict):
                payload = payload.get("res", payload)
                texts = payload.get("rec_texts", [])
                scores = payload.get("rec_scores", [])
                polygons = payload.get("rec_polys") or payload.get("dt_polys") or []
                for text, score, polygon in zip(texts, scores, polygons, strict=False):
                    if str(text).strip():
                        yield OCRText(str(text), _points(polygon), float(score), _language(str(text)))
                continue
            # PaddleOCR 2.x: [[polygon, (text, confidence)], ...]
            rows = item if isinstance(item, (list, tuple)) else []
            if rows and len(rows) == 1 and isinstance(rows[0], list):
                rows = rows[0]
            for row in rows:
                try:
                    polygon, recognition = row
                    text, score = recognition
                except (TypeError, ValueError):
                    continue
                if str(text).strip():
                    yield OCRText(str(text), _points(polygon), float(score), _language(str(text)))
