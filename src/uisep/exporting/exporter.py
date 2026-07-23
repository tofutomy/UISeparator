from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from uisep.core.image_ops import compose_project, normalized_error, safe_slug
from uisep.domain.models import LayerKind, LayerNode, NineSliceStatus
from uisep.domain.project import ProjectStore


@dataclass(slots=True)
class ExportResult:
    destination: Path
    assets: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    psd_backend: str = "none"


def _parse_agbr(colour: str) -> list[float]:
    value = colour.removeprefix("#")
    if len(value) == 6:
        value += "FF"
    if len(value) != 8:
        value = "000000FF"
    red, green, blue, alpha = (int(value[index : index + 2], 16) / 255.0 for index in range(0, 8, 2))
    return [alpha, blue, green, red]


def _psd_blend(psapi: object, mode: str) -> object:
    mapping = {
        "normal": "normal",
        "multiply": "multiply",
        "screen": "screen",
        "add": "linear_dodge",
        "overlay": "overlay",
    }
    enum = psapi.enum.BlendMode
    return getattr(enum, mapping.get(mode, "normal"), enum.normal)


class ProjectExporter:
    def export(self, store: ProjectStore, destination: Path) -> ExportResult:
        destination = destination.resolve()
        destination.mkdir(parents=True, exist_ok=True)
        assets_dir = destination / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        result = ExportResult(destination=destination)

        export_layers: list[dict[str, object]] = []
        used_names: set[str] = set()
        for layer in store.manifest.ordered_layers():
            asset_name = None
            if layer.rgba_asset and layer.kind != LayerKind.GROUP:
                source = store.absolute(layer.rgba_asset)
                if source.exists():
                    stem = safe_slug(layer.name)
                    candidate = f"{stem}.png"
                    index = 2
                    while candidate.lower() in used_names:
                        candidate = f"{stem}-{index}.png"
                        index += 1
                    used_names.add(candidate.lower())
                    target = assets_dir / candidate
                    shutil.copy2(source, target)
                    result.assets.append(target)
                    asset_name = f"assets/{candidate}"
            export_layers.append(self._layout_layer(layer, asset_name))
            if str(layer.nine_slice.status) == NineSliceStatus.SUGGESTED:
                result.warnings.append(f"九宫格尚未确认：{layer.name}")
            if layer.pending_review:
                result.warnings.append(f"图层仍待确认：{layer.name}")
            if layer.kind == LayerKind.TEXT and layer.text and layer.text.confidence < 0.75:
                result.warnings.append(f"低置信度文字：{layer.name}")

        layout = {
            "schemaVersion": store.manifest.schema_version,
            "projectId": store.manifest.project_id,
            "name": store.manifest.name,
            "coordinateSystem": "top-left-pixels",
            "canvas": store.manifest.canvas.model_dump(mode="json"),
            "layers": export_layers,
        }
        (destination / "ui-layout.json").write_text(
            json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        preview = compose_project(store.root, store.manifest)
        preview_path = destination / "preview.png"
        preview.save(preview_path)

        with Image.open(store.main_source_path) as original:
            recomposition_error = normalized_error(original, preview)
        generation_invariants = self._generation_invariants(store)
        if generation_invariants["outsideMaskChangedCount"]:
            result.warnings.append("检测到生成掩码外像素变化")
        report = {
            "schemaVersion": 1,
            "projectId": store.manifest.project_id,
            "warnings": sorted(set(result.warnings)),
            "metrics": {
                "recompositionMeanAbsoluteError": recomposition_error,
                "layerCount": len(store.manifest.layers),
                "pendingReviewCount": sum(layer.pending_review for layer in store.manifest.layers),
                "lowConfidenceCount": sum(layer.confidence.minimum < 0.65 for layer in store.manifest.layers),
                "unconfirmedNineSliceCount": sum(
                    str(layer.nine_slice.status) == NineSliceStatus.SUGGESTED
                    for layer in store.manifest.layers
                ),
                "generationPixelInvariant": generation_invariants,
            },
            "models": [item.model_dump(mode="json") for item in store.manifest.model_profiles],
            "generations": [item.model_dump(mode="json") for item in store.manifest.generations],
            "tasks": [item.model_dump(mode="json") for item in store.manifest.tasks],
            "limitations": [
                "生成内容是候选推断，不代表原始隐藏素材",
                "单张合成图无法唯一恢复半透明图层的原始颜色",
            ],
        }

        psd_path = destination / "ui.psd"
        try:
            self._write_psd_photoshopapi(store, psd_path)
            result.psd_backend = "PhotoshopAPI"
        except Exception as error:  # pragma: no cover - exercised only if native dependency fails
            result.warnings.append(f"PhotoshopAPI 导出失败，已使用兼容 PSD：{error}")
            self._write_psd_fallback(store, psd_path)
            result.psd_backend = "psd-tools"
        report["warnings"] = sorted(set(result.warnings))
        report["psdBackend"] = result.psd_backend
        (destination / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        return result

    @staticmethod
    def _layout_layer(layer: LayerNode, asset_name: str | None) -> dict[str, object]:
        return {
            "id": layer.id,
            "parentId": layer.parent_id,
            "name": layer.name,
            "kind": str(layer.kind),
            "asset": asset_name,
            "bounds": layer.bounds.model_dump(),
            "trim": layer.bounds.model_dump(),
            "anchor": {"x": 0.5, "y": 0.5},
            "transform": layer.transform.model_dump(),
            "zIndex": layer.z_index,
            "visible": layer.visible,
            "opacity": layer.opacity,
            "blendMode": str(layer.blend_mode),
            "confidence": layer.confidence.model_dump(),
            "nineSlice": layer.nine_slice.model_dump(mode="json"),
            "text": layer.text.model_dump(mode="json") if layer.text else None,
            "pendingReview": layer.pending_review,
        }

    @staticmethod
    def _generation_invariants(store: ProjectStore) -> dict[str, object]:
        changed = 0
        checked = 0
        maximum_delta = 0
        with Image.open(store.main_source_path) as opened:
            source = np.asarray(opened.convert("RGBA"), dtype=np.int16)
        for record in store.manifest.generations:
            if record.status != "completed" or not record.mask_asset:
                continue
            mask_path = store.absolute(record.mask_asset)
            if not mask_path.exists():
                continue
            with Image.open(mask_path) as opened:
                mask = np.asarray(opened.convert("L").resize((source.shape[1], source.shape[0]))) > 0
            for asset in record.output_assets:
                path = store.absolute(asset)
                if not path.exists():
                    continue
                with Image.open(path) as opened:
                    output = np.asarray(
                        opened.convert("RGBA").resize((source.shape[1], source.shape[0])), dtype=np.int16
                    )
                checked += 1
                outside_delta = np.abs(output[~mask] - source[~mask])
                delta = int(outside_delta.max()) if outside_delta.size else 0
                maximum_delta = max(maximum_delta, delta)
                if delta:
                    changed += 1
        return {
            "checkedOutputCount": checked,
            "outsideMaskChangedCount": changed,
            "maximumOutsideMaskChannelDelta": maximum_delta,
            "passed": changed == 0,
        }

    def _write_psd_photoshopapi(self, store: ProjectStore, destination: Path) -> None:
        import photoshopapi as psapi

        width = store.manifest.canvas.width
        height = store.manifest.canvas.height
        document = psapi.LayeredFile_8bit(psapi.enum.ColorMode.rgb, width, height)
        document.dpi = 72
        groups: dict[str, object] = {}

        for layer in store.manifest.ordered_layers():
            if layer.kind != LayerKind.GROUP:
                continue
            group = psapi.GroupLayer_8bit(
                layer.name[:255],
                opacity=layer.opacity,
                is_visible=layer.visible,
                is_locked=layer.locked,
            )
            groups[layer.id] = group

        for layer in store.manifest.ordered_layers():
            if layer.kind == LayerKind.GROUP:
                node = groups[layer.id]
            elif layer.kind == LayerKind.TEXT and layer.text:
                style = layer.text.style
                node = psapi.TextLayer_8bit(
                    layer.name[:255],
                    layer.text.content,
                    font=style.font_family or "ArialMT",
                    font_size=style.font_size,
                    fill_color=_parse_agbr(style.color),
                    position_x=float(layer.bounds.x),
                    position_y=float(layer.bounds.y + style.font_size),
                    box_width=float(layer.bounds.width),
                    box_height=float(layer.bounds.height),
                    opacity=layer.opacity,
                    blend_mode=_psd_blend(psapi, str(layer.blend_mode)),
                    is_visible=layer.visible,
                    is_locked=layer.locked,
                )
                try:
                    node.set_style_normal_faux_bold(style.bold)
                    node.set_style_normal_faux_italic(style.italic)
                    node.set_style_normal_tracking(style.tracking)
                    if style.stroke_width > 0:
                        node.set_style_normal_stroke_flag(True)
                        node.set_style_normal_stroke_color(_parse_agbr(style.stroke_color))
                        node.set_style_normal_outline_width(style.stroke_width)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    pass
            elif layer.rgba_asset:
                with Image.open(store.absolute(layer.rgba_asset)) as opened:
                    data = np.asarray(opened.convert("RGBA"), dtype=np.uint8)
                channels = np.moveaxis(data, 2, 0).copy()
                # ImageLayer's constructor ultimately serialises the layer
                # centre in document coordinates.  Passing a canvas-relative
                # offset produces negative PSD bounds in current PhotoshopAPI.
                pos_x = int(round(layer.bounds.x + data.shape[1] / 2))
                pos_y = int(round(layer.bounds.y + data.shape[0] / 2))
                node = psapi.ImageLayer_8bit(
                    channels,
                    layer.name[:255],
                    width=data.shape[1],
                    height=data.shape[0],
                    pos_x=pos_x,
                    pos_y=pos_y,
                    opacity=layer.opacity,
                    blend_mode=_psd_blend(psapi, str(layer.blend_mode)),
                    is_visible=layer.visible,
                    is_locked=layer.locked,
                )
            else:
                continue

            parent = groups.get(layer.parent_id or "")
            if parent is not None:
                parent.add_layer(node)
            elif layer.kind != LayerKind.GROUP or layer.parent_id is None:
                document.add_layer(node)

        document.write(destination)

    def _write_psd_fallback(self, store: ProjectStore, destination: Path) -> None:
        from psd_tools import PSDImage

        psd = PSDImage.new("RGBA", (store.manifest.canvas.width, store.manifest.canvas.height), color=0)
        for layer in store.manifest.ordered_layers():
            if not layer.rgba_asset or layer.kind == LayerKind.GROUP:
                continue
            with Image.open(store.absolute(layer.rgba_asset)) as image:
                pixel = psd.create_pixel_layer(
                    image.convert("RGBA"),
                    name=layer.name,
                    left=layer.bounds.x,
                    top=layer.bounds.y,
                )
                pixel.visible = layer.visible
                pixel.opacity = int(round(layer.opacity * 255))
        psd.save(destination)
