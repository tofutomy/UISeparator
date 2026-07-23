from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from PIL import Image

from uisep.core.image_ops import bbox_iou
from uisep.domain.models import LayerKind, LayerNode


def containment(inner: LayerNode, outer: LayerNode) -> float:
    left = max(inner.bounds.x, outer.bounds.x)
    top = max(inner.bounds.y, outer.bounds.y)
    right = min(inner.bounds.right, outer.bounds.right)
    bottom = min(inner.bounds.bottom, outer.bounds.bottom)
    overlap = max(0, right - left) * max(0, bottom - top)
    return overlap / max(1, inner.bounds.width * inner.bounds.height)


def infer_hierarchy(layers: list[LayerNode]) -> None:
    """Infer parents and a stable back-to-front order from containment."""

    candidates = [layer for layer in layers if layer.kind not in {LayerKind.BACKGROUND, LayerKind.GROUP}]
    for child in candidates:
        if child.parent_id:
            continue
        containers = [
            parent
            for parent in candidates
            if parent.id != child.id
            and parent.kind in {LayerKind.PANEL, LayerKind.CONTROL, LayerKind.BADGE}
            and parent.bounds.width * parent.bounds.height > child.bounds.width * child.bounds.height
            and containment(child, parent) >= 0.88
        ]
        if containers:
            child.parent_id = min(containers, key=lambda item: item.bounds.width * item.bounds.height).id
    background = [layer for layer in layers if layer.kind == LayerKind.BACKGROUND]
    remaining = [layer for layer in layers if layer.kind != LayerKind.BACKGROUND]
    remaining.sort(
        key=lambda item: (-(item.bounds.width * item.bounds.height), item.z_index, item.name.casefold())
    )
    for index, layer in enumerate([*background, *remaining]):
        layer.z_index = index


def mark_mask_conflicts(
    layers: Iterable[LayerNode],
    masks: dict[str, Image.Image],
    *,
    threshold: float = 0.35,
) -> list[tuple[str, str, float]]:
    items = [layer for layer in layers if layer.id in masks and layer.kind != LayerKind.BACKGROUND]
    conflicts: list[tuple[str, str, float]] = []
    for index, first in enumerate(items):
        a = np.asarray(masks[first.id].convert("L"), dtype=np.uint8) > 127
        for second in items[index + 1 :]:
            if bbox_iou(first.bounds, second.bounds) <= 0.05:
                continue
            b = np.asarray(masks[second.id].convert("L"), dtype=np.uint8) > 127
            overlap = np.logical_and(a, b).sum()
            ratio = float(overlap) / max(1, min(int(a.sum()), int(b.sum())))
            if ratio >= threshold and first.parent_id != second.id and second.parent_id != first.id:
                conflicts.append((first.id, second.id, ratio))
                first.pending_review = second.pending_review = True
                note = f"掩码与 {second.name} 重叠 {ratio:.0%}"
                if note not in first.notes:
                    first.notes.append(note)
                note = f"掩码与 {first.name} 重叠 {ratio:.0%}"
                if note not in second.notes:
                    second.notes.append(note)
    return conflicts
