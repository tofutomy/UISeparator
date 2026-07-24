import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from uisep.core.image_ops import (
    color_crop_mask,
    composite_inside_mask,
    create_rgba_from_mask,
    fuse_alpha_masks,
    mask_bounds,
    refine_mask,
)


def test_generated_pixels_are_exactly_limited_to_mask() -> None:
    original = Image.new("RGBA", (32, 24), (12, 34, 56, 255))
    generated = Image.new("RGBA", (32, 24), (240, 120, 20, 255))
    mask = Image.new("L", original.size, 0)
    ImageDraw.Draw(mask).rectangle((8, 6, 20, 16), fill=255)
    output = composite_inside_mask(original, generated, mask)
    src = np.asarray(original)
    out = np.asarray(output)
    allowed = np.asarray(mask) > 0
    assert np.array_equal(out[~allowed], src[~allowed])
    assert np.all(out[allowed, :3] == np.array([240, 120, 20]))


def test_alpha_fusion_keeps_valid_bounds() -> None:
    sam = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(sam).ellipse((12, 12, 50, 50), fill=255)
    layered = sam.filter(ImageFilter.GaussianBlur(2))
    source = Image.new("RGB", sam.size, (80, 100, 120))
    fused = fuse_alpha_masks(sam, layered, source=source)
    bounds = mask_bounds(fused)
    assert fused.mode == "L"
    assert bounds is not None
    assert bounds.width >= 35


def test_alpha_cutoff_removes_low_alpha_and_preserves_high_alpha() -> None:
    mask = Image.fromarray(np.array([[0, 96, 160, 255]], dtype=np.uint8), mode="L")

    refined = refine_mask(mask, feather=0, alpha_cutoff=0.5)

    assert np.asarray(refined).tolist() == [[0, 0, 160, 255]]


def test_color_crop_can_remove_connected_or_all_matching_regions() -> None:
    source = Image.new("RGB", (9, 3), (0, 0, 255))
    draw = ImageDraw.Draw(source)
    draw.rectangle((0, 0, 2, 2), fill=(200, 30, 30))
    draw.rectangle((6, 0, 8, 2), fill=(208, 35, 34))
    mask = Image.new("L", source.size, 255)

    connected = color_crop_mask(mask, source, (1, 1), tolerance=10, connected=True)
    all_regions = color_crop_mask(mask, source, (1, 1), tolerance=10, connected=False)

    assert connected.getpixel((1, 1)) == 0
    assert connected.getpixel((7, 1)) == 255
    assert connected.getpixel((4, 1)) == 255
    assert all_regions.getpixel((1, 1)) == 0
    assert all_regions.getpixel((7, 1)) == 0
    assert all_regions.getpixel((4, 1)) == 255


def test_color_crop_tolerance_ignores_source_alpha() -> None:
    source = Image.fromarray(
        np.array([[[120, 80, 40, 0], [120, 80, 40, 255]]], dtype=np.uint8)
    )
    mask = Image.new("L", source.size, 255)

    cropped = color_crop_mask(mask, source, (0, 0), tolerance=0, connected=False)

    assert np.asarray(cropped).tolist() == [[0, 0]]


def test_layer_mask_preserves_non_opaque_source_alpha() -> None:
    source = Image.fromarray(
        np.array(
            [
                [
                    [20, 40, 60, 255],
                    [20, 40, 60, 128],
                    [20, 40, 60, 128],
                    [20, 40, 60, 0],
                ]
            ],
            dtype=np.uint8,
        )
    )
    mask = Image.fromarray(np.array([[96, 255, 0, 255]], dtype=np.uint8))

    result = create_rgba_from_mask(source, mask)

    assert result is not None
    rgba, bounds = result
    assert bounds.model_dump() == {"x": 0, "y": 0, "width": 2, "height": 1}
    assert np.asarray(rgba.getchannel("A")).tolist() == [[96, 128]]
