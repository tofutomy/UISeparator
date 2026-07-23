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
    if 0.65 <= aspect <= 1.5 and max(width, height) < min(image_width, image_height) * 0.35:
        return LayerKind.ICON
    if 1.4 <= aspect <= 5.5 and height < image_height * 0.30:
        return LayerKind.CONTROL
    return LayerKind.DECORATION


def classify_ui_bounds(bounds: Bounds, image_width: int, image_height: int) -> LayerKind:
    return _classify_rect(bounds.width, bounds.height, image_width, image_height)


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
                metadata={"source": "opencv-fast"},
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


def detect_ui_candidates_dense(
    image: Image.Image,
    max_components: int = 192,
) -> list[ComponentProposal]:
    """Scan the whole canvas for visible UI regions using complementary cues.

    This deliberately favours recall over precision.  The returned rectangles
    are intended to be refined by SAM, not exported as final masks.
    """

    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    canvas_area = width * height
    min_area = max(64, int(canvas_area * 0.00005))
    max_area = int(canvas_area * 0.92)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    raw: list[tuple[Bounds, float, str]] = []

    def add_region(
        x: int,
        y: int,
        region_width: int,
        region_height: int,
        confidence: float,
        source: str,
    ) -> None:
        area = region_width * region_height
        if (
            region_width < 4
            or region_height < 4
            or area < min_area
            or area > max_area
        ):
            return
        bounds = clamp_bounds(
            Bounds(x=x, y=y, width=region_width, height=region_height),
            width,
            height,
        )
        raw.append((bounds, max(0.25, min(0.84, confidence)), source))

    # Multiple edge scales retain both thin borders and broad panel outlines.
    for low, high, kernel_size in ((18, 55, 3), (38, 115, 5), (70, 180, 3)):
        channel_edges = [cv2.Canny(gray, low, high)]
        for channel in cv2.split(rgb):
            channel_edges.append(cv2.Canny(channel, low, high))
        edges = np.maximum.reduce(channel_edges)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        connected = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
        contours, _ = cv2.findContours(connected, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, region_width, region_height = cv2.boundingRect(contour)
            area = region_width * region_height
            if area <= 0:
                continue
            extent = cv2.contourArea(contour) / area
            if extent < 0.025:
                continue
            confidence = 0.38 + min(0.28, extent * 0.4)
            add_region(x, y, region_width, region_height, confidence, "dense-edge")

    # MSER catches compact icons, badges and text-like decorations that do not
    # produce a closed outer contour.
    try:
        regions, boxes = cv2.MSER_create().detectRegions(gray)
        for region, box in zip(regions, boxes, strict=False):
            x, y, region_width, region_height = (int(value) for value in box)
            area = max(1, region_width * region_height)
            fill = len(region) / area
            if fill < 0.08:
                continue
            add_region(
                x,
                y,
                region_width,
                region_height,
                0.42 + min(0.28, fill * 0.35),
                "dense-mser",
            )
    except cv2.error:
        pass

    # Quantised Lab connected regions recover flat or softly shaded surfaces.
    scale = min(1.0, 640.0 / max(width, height))
    small_width = max(1, round(width * scale))
    small_height = max(1, round(height * scale))
    small = cv2.resize(rgb, (small_width, small_height), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    bins = (lab.astype(np.uint16) // 32).astype(np.uint16)
    codes = bins[..., 0] * 64 + bins[..., 1] * 8 + bins[..., 2]
    values, counts = np.unique(codes, return_counts=True)
    minimum_small_area = max(8, round(min_area * scale * scale * 0.5))
    ranked_codes = [
        int(values[index])
        for index in np.argsort(counts)[::-1]
        if int(counts[index]) >= minimum_small_area
    ][:96]
    inverse_scale = 1.0 / scale
    for code in ranked_codes:
        binary = np.where(codes == code, 255, 0).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for index in range(1, count):
            x, y, region_width, region_height, pixels = (
                int(value) for value in stats[index]
            )
            area = max(1, region_width * region_height)
            fill = pixels / area
            if pixels < minimum_small_area or fill < 0.12:
                continue
            add_region(
                round(x * inverse_scale),
                round(y * inverse_scale),
                max(1, round(region_width * inverse_scale)),
                max(1, round(region_height * inverse_scale)),
                0.40 + min(0.24, fill * 0.3),
                "dense-colour",
            )

    raw.sort(
        key=lambda item: (
            -item[1],
            -(item[0].width * item[0].height),
            item[0].y,
            item[0].x,
        )
    )
    accepted: list[tuple[Bounds, float, str]] = []
    for bounds, confidence, source in raw:
        area = bounds.width * bounds.height
        duplicate = False
        for previous, _, _ in accepted:
            previous_area = previous.width * previous.height
            same_edges = (
                abs(bounds.x - previous.x) <= 3
                and abs(bounds.y - previous.y) <= 3
                and abs(bounds.right - previous.right) <= 3
                and abs(bounds.bottom - previous.bottom) <= 3
            )
            similar_area = min(area, previous_area) / max(1, max(area, previous_area)) >= 0.78
            if bbox_iou(bounds, previous) >= 0.88 or (same_edges and similar_area):
                duplicate = True
                break
        if duplicate:
            continue
        accepted.append((bounds, confidence, source))
        if len(accepted) >= max_components:
            break

    accepted.sort(key=lambda item: item[0].width * item[0].height, reverse=True)
    proposals: list[ComponentProposal] = []
    for index, (bounds, confidence, source) in enumerate(accepted, start=1):
        kind = _classify_rect(bounds.width, bounds.height, width, height)
        proposals.append(
            ComponentProposal(
                name=f"扫描 {kind.value} {index}",
                kind=kind,
                bounds=bounds,
                confidence=confidence,
                z_hint=index,
                prompt=kind.value,
                metadata={"source": source},
            )
        )
    return proposals


def merge_proposals(
    primary: list[ComponentProposal],
    secondary: list[ComponentProposal],
    iou_threshold: float = 0.65,
    *,
    preserve_primary: bool = False,
) -> list[ComponentProposal]:
    merged = list(primary)
    for candidate in secondary:
        match = next(
            (item for item in merged if bbox_iou(item.bounds, candidate.bounds) >= iou_threshold), None
        )
        if match is None:
            merged.append(candidate)
            continue
        primary_source = match.metadata.get("source")
        candidate_source = candidate.metadata.get("source")
        selected_source = primary_source
        if candidate.confidence > match.confidence and not preserve_primary:
            match.name = candidate.name
            match.kind = candidate.kind
            match.bounds = candidate.bounds
            match.prompt = candidate.prompt
            match.parent_hint = candidate.parent_hint
            selected_source = candidate_source or primary_source
        match.confidence = max(match.confidence, candidate.confidence)
        match.metadata.update(
            key_value for key_value in candidate.metadata.items() if key_value[0] != "source"
        )
        sources = {
            str(source)
            for source in (primary_source, candidate_source)
            if source
        }
        if selected_source:
            match.metadata["source"] = selected_source
        if len(sources) > 1:
            match.metadata["sources"] = sorted(sources)
    return merged
