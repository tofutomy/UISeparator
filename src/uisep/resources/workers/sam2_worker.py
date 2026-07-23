from __future__ import annotations

import argparse
import json
import math
import traceback
from contextlib import nullcontext
from pathlib import Path


def emit(event_type: str, **payload: object) -> None:
    print(json.dumps({"type": event_type, **payload}, ensure_ascii=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--points-per-crop", type=int, default=32)
    parser.add_argument("--points-per-batch", type=int, default=64)
    parser.add_argument("--crop-layers", type=int, default=1)
    parser.add_argument("--pred-iou-threshold", type=float, default=0.86)
    parser.add_argument("--stability-threshold", type=float, default=0.90)
    parser.add_argument("--minimum-area", type=int, default=64)
    parser.add_argument("--maximum-masks", type=int, default=512)
    return parser.parse_args()


def mask_array(mask, numpy):
    if hasattr(mask, "detach"):
        values = mask.detach().to("cpu").numpy()
    else:
        values = numpy.asarray(mask)
    values = numpy.squeeze(values)
    if values.ndim != 2:
        raise ValueError(f"无效的 SAM2.1 掩码形状：{values.shape}")
    return values > 0


def patch_sam2_fast_nms() -> None:
    """Keep boxes and scores in the same dtype for torchvision NMS.

    Transformers 4.57.x converts SAM2 mask boxes to float32 but leaves IoU
    scores in the model dtype.  BF16 inference therefore fails inside
    torchvision with ``dets should have the same type as scores``.
    """
    import transformers.models.sam2.image_processing_sam2_fast as sam2_fast

    original = sam2_fast._post_process_for_mask_generation

    def compatible_postprocess(rle_masks, iou_scores, mask_boxes, threshold=0.7):
        return original(rle_masks, iou_scores.float(), mask_boxes, threshold)

    sam2_fast._post_process_for_mask_generation = compatible_postprocess


def crop_windows(
    width: int,
    height: int,
    layers: int,
    overlap_ratio: float = 512 / 1500,
) -> list[tuple[int, int, int, int, int]]:
    """Return SAM-style overlapping crops without using the broken fast batch path."""
    windows = [(0, 0, width, height, 0)]
    short_side = min(width, height)
    for layer in range(1, max(0, layers) + 1):
        crops_per_side = 2**layer
        overlap = int(overlap_ratio * short_side * (2 / crops_per_side))
        crop_width = math.ceil((width + overlap * (crops_per_side - 1)) / crops_per_side)
        crop_height = math.ceil((height + overlap * (crops_per_side - 1)) / crops_per_side)
        step_x = max(1, crop_width - overlap)
        step_y = max(1, crop_height - overlap)
        for row in range(crops_per_side):
            for column in range(crops_per_side):
                left = min(column * step_x, max(0, width - crop_width))
                top = min(row * step_y, max(0, height - crop_height))
                right = min(width, left + crop_width)
                bottom = min(height, top + crop_height)
                window = (left, top, right, bottom, layer)
                if window not in windows:
                    windows.append(window)
    return windows


def touches_interior_crop_edge(
    bounds: tuple[int, int, int, int],
    crop_size: tuple[int, int],
    window: tuple[int, int, int, int, int],
    image_size: tuple[int, int],
    margin: int = 2,
) -> bool:
    left, top, right, bottom = bounds
    crop_width, crop_height = crop_size
    crop_left, crop_top, crop_right, crop_bottom, _ = window
    image_width, image_height = image_size
    return (
        (left <= margin and crop_left > 0)
        or (top <= margin and crop_top > 0)
        or (right >= crop_width - margin and crop_right < image_width)
        or (bottom >= crop_height - margin and crop_bottom < image_height)
    )


def mask_iou(first, second, numpy) -> float:
    first_left, first_top, first_right, first_bottom = first["bounds"]
    second_left, second_top, second_right, second_bottom = second["bounds"]
    left = max(first_left, second_left)
    top = max(first_top, second_top)
    right = min(first_right, second_right)
    bottom = min(first_bottom, second_bottom)
    if right <= left or bottom <= top:
        return 0.0
    first_region = first["mask"][
        top - first_top : bottom - first_top,
        left - first_left : right - first_left,
    ]
    second_region = second["mask"][
        top - second_top : bottom - second_top,
        left - second_left : right - second_left,
    ]
    intersection = int(numpy.logical_and(first_region, second_region).sum())
    if not intersection:
        return 0.0
    union = int(first["area"]) + int(second["area"]) - intersection
    return intersection / max(1, union)


def run() -> int:
    args = parse_args()
    emit("progress", message="加载 SAM2.1 GPU 运行时", value=0.02)
    import numpy
    import torch
    from PIL import Image
    from transformers import Sam2Model, Sam2Processor
    from transformers.pipelines import MaskGenerationPipeline

    patch_sam2_fast_nms()
    if not torch.cuda.is_available():
        raise RuntimeError("当前 Python 没有可用 CUDA；请使用 ComfyUI 自带的 GPU Python")
    model_dir = args.model_dir.resolve()
    for filename in ("config.json", "processor_config.json", "model.safetensors"):
        if not (model_dir / filename).is_file():
            raise FileNotFoundError(f"SAM2.1 模型缺少 {filename}")

    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    emit("progress", message="加载 SAM2.1 Hiera Large 权重", value=0.08)
    model = Sam2Model.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype=dtype,
    ).eval()
    processor = Sam2Processor.from_pretrained(model_dir, local_files_only=True)
    generator = MaskGenerationPipeline(
        model=model,
        image_processor=processor.image_processor,
        device=device,
    )

    with Image.open(args.input) as opened:
        image = opened.convert("RGB")
    image_area = image.width * image.height
    windows = crop_windows(image.width, image.height, args.crop_layers)
    emit("progress", message="SAM2.1 密集点与多裁剪自动分割", value=0.18)
    autocast = (
        torch.autocast(device_type="cuda", dtype=dtype)
        if device.type == "cuda"
        else nullcontext()
    )
    candidates: list[dict[str, object]] = []
    with torch.inference_mode(), autocast:
        for crop_index, window in enumerate(windows):
            crop_left, crop_top, crop_right, crop_bottom, layer = window
            cropped = image.crop((crop_left, crop_top, crop_right, crop_bottom))
            outputs = generator(
                cropped,
                points_per_crop=max(8, args.points_per_crop),
                points_per_batch=max(1, args.points_per_batch),
                crops_n_layers=0,
                pred_iou_thresh=max(0.0, min(1.0, args.pred_iou_threshold)),
                stability_score_thresh=max(0.0, min(1.0, args.stability_threshold)),
                crops_nms_thresh=0.7,
                max_hole_area=max(0, args.minimum_area),
                max_sprinkle_area=max(0, args.minimum_area // 2),
                output_bboxes_mask=True,
            )
            raw_masks = list(outputs.get("masks", []))
            raw_scores = outputs.get("scores", [])
            ranked_crop: list[tuple[float, object]] = []
            for index, mask in enumerate(raw_masks):
                score = raw_scores[index]
                if hasattr(score, "item"):
                    score = score.item()
                ranked_crop.append((float(score), mask))
            ranked_crop.sort(key=lambda item: item[0], reverse=True)
            per_crop_limit = max(64, args.maximum_masks)
            for score, mask in ranked_crop[:per_crop_limit]:
                values = mask_array(mask, numpy)
                area = int(values.sum())
                if area < max(1, args.minimum_area) or area >= image_area * 0.92:
                    continue
                rows, columns = numpy.where(values)
                if not len(columns):
                    continue
                local_left, local_right = int(columns.min()), int(columns.max()) + 1
                local_top, local_bottom = int(rows.min()), int(rows.max()) + 1
                local_bounds = (local_left, local_top, local_right, local_bottom)
                if local_right - local_left < 3 or local_bottom - local_top < 3:
                    continue
                if touches_interior_crop_edge(
                    local_bounds,
                    cropped.size,
                    window,
                    image.size,
                ):
                    continue
                candidates.append(
                    {
                        "score": score,
                        "area": area,
                        "layer": layer,
                        "bounds": (
                            crop_left + local_left,
                            crop_top + local_top,
                            crop_left + local_right,
                            crop_top + local_bottom,
                        ),
                        "mask": values[
                            local_top:local_bottom,
                            local_left:local_right,
                        ].copy(),
                    }
                )
            del outputs
            emit(
                "progress",
                message=f"SAM2.1 完成裁剪 {crop_index + 1}/{len(windows)}",
                value=0.18 + 0.66 * (crop_index + 1) / len(windows),
            )

    emit("progress", message="过滤并保存 SAM2.1 掩码", value=0.88)
    candidates.sort(
        key=lambda item: (
            float(item["score"]),
            int(item["layer"]),
            -int(item["area"]),
        ),
        reverse=True,
    )
    accepted: list[dict[str, object]] = []
    for candidate in candidates:
        if any(mask_iou(candidate, previous, numpy) >= 0.86 for previous in accepted):
            continue
        accepted.append(candidate)
        if len(accepted) >= max(1, args.maximum_masks):
            break

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for candidate in accepted:
        left, top, right, bottom = candidate["bounds"]
        values = numpy.zeros((image.height, image.width), dtype=numpy.uint8)
        values[top:bottom, left:right] = candidate["mask"]
        filename = f"mask-{len(records):04d}.png"
        Image.fromarray(values * 255, mode="L").save(
            output_dir / filename,
            optimize=False,
        )
        records.append(
            {
                "file": filename,
                "score": candidate["score"],
                "area": candidate["area"],
                "bounds": {
                    "x": left,
                    "y": top,
                    "width": right - left,
                    "height": bottom - top,
                },
            }
        )
        if len(records) >= max(1, args.maximum_masks):
            break

    manifest = output_dir / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "model": "facebook/sam2.1-hiera-large",
                "imageSize": {"width": image.width, "height": image.height},
                "parameters": {
                    "pointsPerCrop": args.points_per_crop,
                    "pointsPerBatch": args.points_per_batch,
                    "cropLayers": args.crop_layers,
                    "cropCount": len(windows),
                    "cropStrategy": "sam-overlap-independent",
                    "predIouThreshold": args.pred_iou_threshold,
                    "stabilityThreshold": args.stability_threshold,
                    "minimumArea": args.minimum_area,
                },
                "masks": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    emit("progress", message=f"SAM2.1 生成 {len(records)} 个有效掩码", value=1.0)
    emit("result", manifest=str(manifest))
    del generator, processor, model
    torch.cuda.empty_cache()
    return 0


def main() -> int:
    try:
        return run()
    except Exception as error:
        emit("error", message=str(error), traceback=traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
