import sys
from pathlib import Path

import numpy as np
from PIL import Image

from uisep.resources.workers.sam2_worker import (
    crop_windows,
    mask_iou,
    touches_interior_crop_edge,
)
from uisep.services.sam2_automatic import (
    Sam2AutomaticMaskService,
    Sam2AutomaticOptions,
)


def _model_directory(root: Path) -> Path:
    model = root / "model"
    model.mkdir()
    for filename in ("config.json", "processor_config.json", "model.safetensors"):
        (model / filename).write_bytes(b"{}")
    return model


def test_sam2_worker_result_is_loaded_and_validated(tmp_path: Path) -> None:
    worker = tmp_path / "fake_worker.py"
    worker.write_text(
        "\n".join(
            [
                "import argparse, json",
                "from pathlib import Path",
                "from PIL import Image, ImageDraw",
                "parser = argparse.ArgumentParser(add_help=False)",
                "parser.add_argument('--output-dir', type=Path, required=True)",
                "args, _ = parser.parse_known_args()",
                "args.output_dir.mkdir(parents=True, exist_ok=True)",
                "mask = Image.new('L', (32, 24), 0)",
                "ImageDraw.Draw(mask).rectangle((4, 5, 15, 16), fill=255)",
                "mask.save(args.output_dir / 'mask-0000.png')",
                "manifest = {'masks': [{'file': 'mask-0000.png', 'score': 0.93, "
                "'area': 144, 'bounds': {'x': 4, 'y': 5, 'width': 12, 'height': 12}}]}",
                "(args.output_dir / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')",
                "print(json.dumps({'type': 'progress', 'message': 'fake', 'value': 0.5}), flush=True)",
                "print(json.dumps({'type': 'result', "
                "'manifest': str(args.output_dir / 'manifest.json')}), flush=True)",
            ]
        ),
        encoding="utf-8",
    )
    model = _model_directory(tmp_path)
    source = tmp_path / "source.png"
    Image.new("RGB", (32, 24), "navy").save(source)
    service = Sam2AutomaticMaskService(
        tmp_path,
        python=Path(sys.executable),
        worker=worker,
        timeout=10,
    )
    progress: list[tuple[str, float | None]] = []

    masks = service.generate(
        model,
        source,
        tmp_path / "output",
        options=Sam2AutomaticOptions(maximum_masks=16),
        progress=lambda message, value: progress.append((message, value)),
    )

    assert len(masks) == 1
    assert masks[0].bounds.model_dump() == {"x": 4, "y": 5, "width": 12, "height": 12}
    assert masks[0].score == 0.93
    assert masks[0].mask.getpixel((8, 8)) == 255
    assert progress == [("fake", 0.5)]


def test_sam2_runtime_reports_incomplete_model(tmp_path: Path) -> None:
    worker = tmp_path / "worker.py"
    worker.write_text("", encoding="utf-8")
    model = tmp_path / "model"
    model.mkdir()
    service = Sam2AutomaticMaskService(
        tmp_path,
        python=Path(sys.executable),
        worker=worker,
    )

    status = service.validate(model)

    assert not status.available
    assert any("model.safetensors" in problem for problem in status.problems)


def test_sam2_manual_crop_grid_covers_full_image() -> None:
    windows = crop_windows(1672, 941, 1)

    assert len(windows) == 5
    assert windows[0] == (0, 0, 1672, 941, 0)
    assert windows[1] == (0, 0, 997, 631, 1)
    assert windows[-1] == (675, 310, 1672, 941, 1)


def test_sam2_rejects_only_internal_crop_edges() -> None:
    full = (0, 0, 100, 80, 0)
    child = (20, 0, 80, 60, 1)

    assert not touches_interior_crop_edge((0, 5, 40, 40), (100, 80), full, (100, 80))
    assert touches_interior_crop_edge((0, 5, 40, 40), (60, 60), child, (100, 80))
    assert touches_interior_crop_edge((10, 5, 60, 40), (60, 60), child, (100, 80))


def test_sam2_cross_crop_dedup_uses_mask_iou() -> None:
    first = {
        "bounds": (0, 0, 4, 4),
        "mask": np.ones((4, 4), dtype=bool),
        "area": 16,
    }
    duplicate = {
        "bounds": (0, 0, 4, 4),
        "mask": np.ones((4, 4), dtype=bool),
        "area": 16,
    }
    shifted = {
        "bounds": (1, 0, 5, 4),
        "mask": np.ones((4, 4), dtype=bool),
        "area": 16,
    }

    assert mask_iou(first, duplicate, np) == 1.0
    assert mask_iou(first, shifted, np) == 0.6
