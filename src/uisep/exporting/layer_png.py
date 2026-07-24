from __future__ import annotations

from pathlib import Path

from PIL import Image

from uisep.core.image_ops import create_rgba_from_mask
from uisep.domain.models import LayerKind, LayerNode
from uisep.domain.project import ProjectStore


def tight_layer_image(store: ProjectStore, layer: LayerNode) -> Image.Image:
    """Return the layer pixels cropped to the smallest non-transparent rectangle."""

    if str(layer.kind) == LayerKind.GROUP.value:
        raise ValueError("图层组没有可直接导出的像素，请选择一个图像图层。")

    image: Image.Image | None = None
    if layer.rgba_asset:
        rgba_path = store.absolute(layer.rgba_asset)
        if rgba_path.is_file():
            with Image.open(rgba_path) as opened:
                image = opened.convert("RGBA").copy()

    if image is None and layer.mask_asset:
        mask_path = store.absolute(layer.mask_asset)
        if mask_path.is_file():
            with Image.open(store.main_source_path) as source, Image.open(mask_path) as mask:
                result = create_rgba_from_mask(source, mask)
            if result is not None:
                image = result[0]

    if image is None:
        raise ValueError("当前图层没有可导出的 RGBA 或掩码资源。")

    alpha_bounds = image.getchannel("A").getbbox()
    if alpha_bounds is None:
        raise ValueError("当前图层没有非透明像素。")
    return image.crop(alpha_bounds)


def export_layer_png(store: ProjectStore, layer: LayerNode, destination: Path) -> tuple[int, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    image = tight_layer_image(store, layer)
    image.save(destination, format="PNG", optimize=False)
    return image.size
