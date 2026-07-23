import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from uisep.core.image_ops import composite_inside_mask, fuse_alpha_masks, mask_bounds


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
