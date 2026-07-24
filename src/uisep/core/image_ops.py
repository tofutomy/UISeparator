from __future__ import annotations

import hashlib
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageFilter

from uisep.domain.models import BlendMode, Bounds, ProjectManifest


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def normalise_image(source: Path, destination: Path) -> tuple[int, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as opened:
        opened.load()
        image = opened.convert("RGBA")
        icc = opened.info.get("icc_profile")
        if icc:
            try:
                source_profile = ImageCms.ImageCmsProfile(bytes(icc))
                target_profile = ImageCms.createProfile("sRGB")
                image = ImageCms.profileToProfile(image, source_profile, target_profile, outputMode="RGBA")
            except (OSError, TypeError, ValueError):
                pass
        image.save(destination, format="PNG", optimize=False)
        return image.size


def mask_bounds(mask: Image.Image | np.ndarray) -> Bounds | None:
    values = np.asarray(mask.convert("L") if isinstance(mask, Image.Image) else mask)
    rows, cols = np.where(values > 0)
    if not len(cols):
        return None
    left, right = int(cols.min()), int(cols.max()) + 1
    top, bottom = int(rows.min()), int(rows.max()) + 1
    return Bounds(x=left, y=top, width=right - left, height=bottom - top)


def rectangular_mask(size: tuple[int, int], bounds: Bounds, feather: int = 0) -> Image.Image:
    width, height = size
    data = np.zeros((height, width), dtype=np.uint8)
    x1 = max(0, bounds.x)
    y1 = max(0, bounds.y)
    x2 = min(width, bounds.right)
    y2 = min(height, bounds.bottom)
    data[y1:y2, x1:x2] = 255
    result = Image.fromarray(data, mode="L")
    return result.filter(ImageFilter.GaussianBlur(feather)) if feather else result


def grabcut_mask(image: Image.Image, bounds: Bounds, iterations: int = 3) -> Image.Image:
    rgb = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    height, width = rgb.shape[:2]
    x = max(0, min(bounds.x, width - 1))
    y = max(0, min(bounds.y, height - 1))
    w = max(1, min(bounds.width, width - x))
    h = max(1, min(bounds.height, height - y))
    mask = np.zeros((height, width), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    if w >= width - 2 or h >= height - 2 or w * h < 64:
        return rectangular_mask((width, height), Bounds(x=x, y=y, width=w, height=h))
    try:
        cv2.grabCut(rgb, mask, (x, y, w, h), bg_model, fg_model, iterations, cv2.GC_INIT_WITH_RECT)
        binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        binary = np.asarray(rectangular_mask((width, height), Bounds(x=x, y=y, width=w, height=h)))
    return Image.fromarray(binary, mode="L")


def refine_mask(
    mask: Image.Image,
    expand: int = 0,
    feather: float = 1.0,
    alpha_cutoff: float = 0.0,
) -> Image.Image:
    data = np.array(mask.convert("L"), copy=True)
    cutoff = int(np.ceil(max(0.0, min(1.0, alpha_cutoff)) * 255.0))
    if cutoff:
        data[data < cutoff] = 0
    if expand:
        radius = max(1, abs(expand))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
        op = cv2.dilate if expand > 0 else cv2.erode
        data = op(data, kernel, iterations=1)
    result = Image.fromarray(data, mode="L")
    if feather > 0:
        result = result.filter(ImageFilter.GaussianBlur(float(feather)))
    return result


def color_crop_mask(
    mask: Image.Image,
    source: Image.Image,
    point: tuple[int, int],
    tolerance: int = 0,
    *,
    connected: bool = True,
) -> Image.Image:
    """Remove mask pixels whose source RGB matches the sampled point.

    Tolerance is the maximum absolute difference allowed in every RGB channel;
    source and mask alpha values do not participate in colour matching. Connected
    mode removes only the eight-connected matching component containing the
    sampled point; non-connected mode removes every matching pixel.
    """

    size = mask.size
    alpha = np.asarray(mask.convert("L"), dtype=np.uint8)
    rgb = np.asarray(source.convert("RGB").resize(size), dtype=np.int16)
    x = max(0, min(int(point[0]), size[0] - 1))
    y = max(0, min(int(point[1]), size[1] - 1))
    target = rgb[y, x]
    limit = max(0, min(255, int(tolerance)))
    matches = (np.max(np.abs(rgb - target), axis=2) <= limit) & (alpha > 0)

    if connected:
        if not matches[y, x]:
            return mask.convert("L").copy()
        _, labels = cv2.connectedComponents(matches.astype(np.uint8), connectivity=8)
        matches = labels == labels[y, x]

    cropped = np.where(matches, 0, alpha).astype(np.uint8)
    return Image.fromarray(cropped, mode="L")


def fuse_alpha_masks(
    sam_mask: Image.Image,
    layered_alpha: Image.Image | None = None,
    foreground_prior: Image.Image | None = None,
    *,
    source: Image.Image | None = None,
) -> Image.Image:
    """Fuse segmentation/RGBA/foreground priors and refine uncertain edges.

    Certain foreground/background pixels are kept fixed.  Closed-form matting
    is applied only to the narrow disagreement band, and failure safely falls
    back to the weighted consensus.
    """

    size = sam_mask.size
    arrays = [np.asarray(sam_mask.convert("L"), dtype=np.float32) / 255.0]
    weights = [0.55]
    if layered_alpha is not None:
        arrays.append(np.asarray(layered_alpha.convert("L").resize(size), dtype=np.float32) / 255.0)
        weights.append(0.30)
    if foreground_prior is not None:
        arrays.append(np.asarray(foreground_prior.convert("L").resize(size), dtype=np.float32) / 255.0)
        weights.append(0.15)
    weight_sum = sum(weights)
    consensus = sum(array * weight for array, weight in zip(arrays, weights, strict=True)) / weight_sum
    spread = np.max(np.stack(arrays), axis=0) - np.min(np.stack(arrays), axis=0)
    if source is not None and np.any((spread > 0.12) | ((consensus > 0.03) & (consensus < 0.97))):
        try:
            from pymatting import estimate_alpha_cf

            trimap = np.full(consensus.shape, 0.5, dtype=np.float64)
            trimap[consensus <= 0.03] = 0.0
            trimap[consensus >= 0.97] = 1.0
            rgb = np.asarray(source.convert("RGB").resize(size), dtype=np.float64) / 255.0
            matte = np.clip(estimate_alpha_cf(rgb, trimap), 0.0, 1.0)
            uncertain = trimap == 0.5
            consensus[uncertain] = matte[uncertain] * 0.65 + consensus[uncertain] * 0.35
        except (ImportError, ValueError, RuntimeError, np.linalg.LinAlgError):
            pass
    alpha = np.clip(consensus * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(alpha, mode="L")


def composite_inside_mask(original: Image.Image, generated: Image.Image, mask: Image.Image) -> Image.Image:
    """Apply generated pixels only where explicitly allowed by ``mask``."""

    original = original.convert("RGBA")
    generated = generated.convert("RGBA").resize(original.size, Image.Resampling.LANCZOS)
    allowed = mask.convert("L").resize(original.size, Image.Resampling.NEAREST)
    result = Image.composite(generated, original, allowed)
    # The explicit array restoration makes the outside-mask invariant exact,
    # even if a future Pillow conversion changes premultiplication behaviour.
    out = np.asarray(result, dtype=np.uint8).copy()
    src = np.asarray(original, dtype=np.uint8)
    outside = np.asarray(allowed, dtype=np.uint8) == 0
    out[outside] = src[outside]
    return Image.fromarray(out, mode="RGBA")


def create_rgba_from_mask(
    source: Image.Image,
    mask: Image.Image,
) -> tuple[Image.Image, Bounds] | None:
    source = source.convert("RGBA")
    mask = mask.convert("L")
    if mask.size != source.size:
        mask = mask.resize(source.size, Image.Resampling.BILINEAR)
    source_alpha = np.asarray(source.getchannel("A"), dtype=np.uint8)
    mask_alpha = np.asarray(mask, dtype=np.uint8)
    output_alpha = np.where(
        source_alpha < 255,
        np.where(mask_alpha > 0, source_alpha, 0),
        mask_alpha,
    ).astype(np.uint8)
    alpha = Image.fromarray(output_alpha, mode="L")
    bounds = mask_bounds(alpha)
    if bounds is None:
        return None
    rgba = source.copy()
    rgba.putalpha(alpha)
    crop = rgba.crop((bounds.x, bounds.y, bounds.right, bounds.bottom))
    return crop, bounds


def _blend(base: np.ndarray, overlay: np.ndarray, mode: str, opacity: float) -> np.ndarray:
    base_rgb = base[..., :3]
    over_rgb = overlay[..., :3]
    alpha = np.clip(overlay[..., 3:4] * opacity, 0.0, 1.0)
    if mode == BlendMode.MULTIPLY:
        colour = base_rgb * over_rgb
    elif mode == BlendMode.SCREEN:
        colour = 1.0 - (1.0 - base_rgb) * (1.0 - over_rgb)
    elif mode == BlendMode.ADD:
        colour = np.clip(base_rgb + over_rgb, 0.0, 1.0)
    elif mode == BlendMode.OVERLAY:
        colour = np.where(base_rgb <= 0.5, 2 * base_rgb * over_rgb, 1 - 2 * (1 - base_rgb) * (1 - over_rgb))
    else:
        colour = over_rgb
    out_alpha = alpha + base[..., 3:4] * (1.0 - alpha)
    out_rgb = colour * alpha + base_rgb * (1.0 - alpha)
    return np.concatenate((out_rgb, out_alpha), axis=-1)


def compose_project(
    root: Path,
    manifest: ProjectManifest,
    *,
    include_background: bool = True,
    included_layer_ids: set[str] | None = None,
    respect_visibility: bool = True,
) -> Image.Image:
    canvas = np.zeros((manifest.canvas.height, manifest.canvas.width, 4), dtype=np.float32)
    for layer in manifest.ordered_layers():
        if included_layer_ids is not None and layer.id not in included_layer_ids:
            continue
        if (respect_visibility and not layer.visible) or layer.kind == "group" or not layer.rgba_asset:
            continue
        if not include_background and layer.kind == "background":
            continue
        path = root / layer.rgba_asset
        if not path.exists():
            continue
        with Image.open(path) as opened:
            rgba = np.asarray(opened.convert("RGBA"), dtype=np.float32) / 255.0
        x = int(round(layer.bounds.x + layer.transform.translate_x))
        y = int(round(layer.bounds.y + layer.transform.translate_y))
        h, w = rgba.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(manifest.canvas.width, x + w), min(manifest.canvas.height, y + h)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = rgba[y1 - y : y2 - y, x1 - x : x2 - x]
        canvas[y1:y2, x1:x2] = _blend(canvas[y1:y2, x1:x2], crop, str(layer.blend_mode), layer.opacity)
    return Image.fromarray(np.clip(canvas * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGBA")


def error_heatmap(reference: Image.Image, composite: Image.Image) -> Image.Image:
    a = np.asarray(reference.convert("RGB"), dtype=np.int16)
    b = np.asarray(composite.convert("RGB").resize(reference.size), dtype=np.int16)
    delta = np.abs(a - b).mean(axis=2).astype(np.uint8)
    coloured = cv2.applyColorMap(delta, cv2.COLORMAP_TURBO)
    return Image.fromarray(cv2.cvtColor(coloured, cv2.COLOR_BGR2RGBA), mode="RGBA")


def suggest_nine_slice(image: Image.Image) -> tuple[int, int, int, int]:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.float32)
    height, width = rgba.shape[:2]
    if width < 12 or height < 12:
        return 0, 0, 0, 0
    gray = cv2.cvtColor(rgba[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    x_energy = np.mean(np.abs(np.diff(gray, axis=1)), axis=0)
    y_energy = np.mean(np.abs(np.diff(gray, axis=0)), axis=1)
    x_limit = max(2, width // 3)
    y_limit = max(2, height // 3)
    left = int(np.argmax(x_energy[:x_limit])) + 1
    right = width - (int(np.argmax(x_energy[-x_limit:])) + 1)
    top = int(np.argmax(y_energy[:y_limit])) + 1
    bottom = height - (int(np.argmax(y_energy[-y_limit:])) + 1)
    left = max(1, min(left, width // 2 - 1))
    right_margin = max(1, min(width - right, width // 2 - 1))
    top = max(1, min(top, height // 2 - 1))
    bottom_margin = max(1, min(height - bottom, height // 2 - 1))
    return left, top, right_margin, bottom_margin


def align_reference(reference: Image.Image, target: Image.Image) -> tuple[Image.Image, list[float] | None]:
    ref = cv2.cvtColor(np.asarray(reference.convert("RGB")), cv2.COLOR_RGB2GRAY)
    dst = cv2.cvtColor(np.asarray(target.convert("RGB")), cv2.COLOR_RGB2GRAY)
    detector = cv2.ORB_create(nfeatures=4000)
    ref_key, ref_desc = detector.detectAndCompute(ref, None)
    dst_key, dst_desc = detector.detectAndCompute(dst, None)
    if ref_desc is None or dst_desc is None or len(ref_key) < 8 or len(dst_key) < 8:
        return reference.resize(target.size, Image.Resampling.LANCZOS), None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(ref_desc, dst_desc, k=2)
    good = [first for first, second in matches if first.distance < 0.72 * second.distance]
    if len(good) < 8:
        return reference.resize(target.size, Image.Resampling.LANCZOS), None
    source_points = np.float32([ref_key[item.queryIdx].pt for item in good]).reshape(-1, 1, 2)
    target_points = np.float32([dst_key[item.trainIdx].pt for item in good]).reshape(-1, 1, 2)
    matrix, inliers = cv2.findHomography(source_points, target_points, cv2.RANSAC, 4.0)
    if matrix is None or inliers is None or int(inliers.sum()) < 6:
        return reference.resize(target.size, Image.Resampling.LANCZOS), None
    warped = cv2.warpPerspective(
        cv2.cvtColor(np.asarray(reference.convert("RGBA")), cv2.COLOR_RGBA2BGRA),
        matrix,
        target.size,
        flags=cv2.INTER_LANCZOS4,
    )
    return Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGRA2RGBA), mode="RGBA"), matrix.flatten().tolist()


def normalized_error(
    reference: Image.Image, composite: Image.Image, ignore_mask: Image.Image | None = None
) -> float:
    a = np.asarray(reference.convert("RGB"), dtype=np.float32)
    b = np.asarray(composite.convert("RGB").resize(reference.size), dtype=np.float32)
    error = np.abs(a - b).mean(axis=2) / 255.0
    if ignore_mask is not None:
        valid = np.asarray(ignore_mask.convert("L").resize(reference.size)) < 128
        if not np.any(valid):
            return 0.0
        error = error[valid]
    return float(error.mean()) if error.size else 0.0


def safe_slug(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "_" for char in value.strip())
    return cleaned.strip("_") or "layer"


def clamp_bounds(bounds: Bounds, width: int, height: int) -> Bounds:
    x = max(0, min(bounds.x, width - 1))
    y = max(0, min(bounds.y, height - 1))
    right = max(x + 1, min(bounds.right, width))
    bottom = max(y + 1, min(bounds.bottom, height))
    return Bounds(x=x, y=y, width=right - x, height=bottom - y)


def bbox_iou(first: Bounds, second: Bounds) -> float:
    left = max(first.x, second.x)
    top = max(first.y, second.y)
    right = min(first.right, second.right)
    bottom = min(first.bottom, second.bottom)
    intersection = max(0, right - left) * max(0, bottom - top)
    if not intersection:
        return 0.0
    union = first.width * first.height + second.width * second.height - intersection
    return intersection / max(1, union)


def infer_font_size(bounds: Bounds) -> float:
    return max(8.0, min(256.0, math.floor(bounds.height * 0.78)))
