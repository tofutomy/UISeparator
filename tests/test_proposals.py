from pathlib import Path

from PIL import Image

from tests.helpers import make_ui
from uisep.core.proposals import (
    ComponentProposal,
    detect_ui_candidates_dense,
    merge_proposals,
)
from uisep.domain.models import Bounds, LayerKind


def test_dense_candidate_scan_recovers_nested_visible_regions(tmp_path: Path) -> None:
    source = make_ui(tmp_path / "dense.png")
    with Image.open(source) as image:
        proposals = detect_ui_candidates_dense(image, max_components=32)

    assert 3 <= len(proposals) <= 32
    assert any(proposal.kind == LayerKind.PANEL for proposal in proposals)
    assert any(proposal.kind == LayerKind.CONTROL for proposal in proposals)
    assert any(proposal.kind == LayerKind.ICON for proposal in proposals)
    assert all(str(proposal.metadata.get("source", "")).startswith("dense-") for proposal in proposals)


def test_dense_candidate_scan_honours_component_limit(tmp_path: Path) -> None:
    source = make_ui(tmp_path / "limited.png")
    with Image.open(source) as image:
        proposals = detect_ui_candidates_dense(image, max_components=2)

    assert len(proposals) == 2


def test_dense_merge_preserves_primary_semantic_name() -> None:
    semantic = ComponentProposal(
        "开始按钮",
        LayerKind.CONTROL,
        Bounds(x=10, y=10, width=80, height=30),
        confidence=0.65,
        metadata={"source": "qwen3-vl"},
    )
    dense = ComponentProposal(
        "扫描 control 1",
        LayerKind.CONTROL,
        Bounds(x=10, y=10, width=80, height=30),
        confidence=0.82,
        metadata={"source": "dense-mser"},
    )

    merged = merge_proposals([semantic], [dense], preserve_primary=True)

    assert merged == [semantic]
    assert merged[0].name == "开始按钮"
    assert merged[0].metadata["source"] == "qwen3-vl"
    assert merged[0].metadata["sources"] == ["dense-mser", "qwen3-vl"]
