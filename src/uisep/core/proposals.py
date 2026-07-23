from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from uisep.core.image_ops import bbox_iou, clamp_bounds
from uisep.domain.models import Bounds, LayerKind


@dataclass(slots=True)
class ComponentProposal:
    name: str
    kind: LayerKind
    bounds: Bounds
    confidence: float = 0.5
    parent_hint: str | None = None
    z_hint: int = 0
    prompt: str = ""
    text: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def as_vlm_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": str(self.kind),
            "bounds": self.bounds.model_dump(),
            "confidence": self.confidence,
            "parent_hint": self.parent_hint,
            "z_hint": self.z_hint,
            "prompt": self.prompt,
        }


def _classify_rect(width: int, height: int, image_width: int, image_height: int) -> LayerKind:
    area_ratio = width * height / max(1, image_width * image_height)
    aspect = width / max(1, height)
    if area_ratio > 0.35:
        return LayerKind.PANEL
    if aspect > 3.0 and height < image_height * 0.16:
        return LayerKind.PROGRESS
    if 0.65 <= aspect <= 1.5 and max(width, height) < min(image_width, image_height) * 0.25:
        return LayerKind.ICON
    if 1.4 <= aspect <= 5.5 and height < image_height * 0.22:
        return LayerKind.CONTROL
    return LayerKind.DECORATION


def detect_ui_candidates(image: Image.Image, max_components: int = 64) -> list[ComponentProposal]:
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.bilateralFilter(gray, 7, 35, 35)
    edges = cv2.Canny(blurred, 40, 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    connected = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(connected, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(128, int(width * height * 0.00035))
    max_area = int(width * height * 0.92)
    raw: list[ComponentProposal] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < min_area or area > max_area or w < 8 or h < 8:
            continue
        extent = cv2.contourArea(contour) / max(1, area)
        if extent < 0.08:
            continue
        bounds = clamp_bounds(Bounds(x=x, y=y, width=w, height=h), width, height)
        kind = _classify_rect(w, h, width, height)
        raw.append(
            ComponentProposal(
                name=f"{kind.value}_{len(raw) + 1}",
                kind=kind,
                bounds=bounds,
                confidence=min(0.82, 0.35 + extent * 0.5),
                z_hint=int(area),
                prompt=kind.value,
            )
        )
    raw.sort(key=lambda item: item.bounds.width * item.bounds.height, reverse=True)
    accepted: list[ComponentProposal] = []
    for candidate in raw:
        if any(bbox_iou(candidate.bounds, previous.bounds) > 0.88 for previous in accepted):
            continue
        accepted.append(candidate)
        if len(accepted) >= max_components:
            break
    accepted.sort(key=lambda item: item.bounds.width * item.bounds.height, reverse=True)
    for index, candidate in enumerate(accepted):
        candidate.z_hint = index + 1
    return accepted


def merge_proposals(
    primary: list[ComponentProposal],
    secondary: list[ComponentProposal],
    iou_threshold: float = 0.65,
) -> list[ComponentProposal]:
    merged = list(primary)
    for candidate in secondary:
        match = next(
            (item for item in merged if bbox_iou(item.bounds, candidate.bounds) >= iou_threshold), None
        )
        if match is None:
            merged.append(candidate)
            continue
        if candidate.confidence > match.confidence:
            match.name = candidate.name
            match.kind = candidate.kind
            match.bounds = candidate.bounds
            match.prompt = candidate.prompt
            match.parent_hint = candidate.parent_hint
        match.confidence = max(match.confidence, candidate.confidence)
        match.metadata.update(candidate.metadata)
    return merged
