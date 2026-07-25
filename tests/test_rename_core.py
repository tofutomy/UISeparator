from __future__ import annotations

import json

import pytest

from uisep_rename import cli
from uisep_rename.core import (
    RenameOp,
    apply_renames,
    plan_renames,
    rollback,
    sanitize_name,
    scan_images,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hero Icon Sword", "hero_icon_sword"),
        ("hero-icon--sword", "hero_icon_sword"),
        ("  Golden_Sword!!  ", "golden_sword"),
        ("英雄图标 长剑", "image"),
        ("", "image"),
        ("___", "image"),
        ("HP Bar (Red)", "hp_bar_red"),
        ("a" * 100, "a" * 48),
        ("Sword.png", "sword_png"),
    ],
)
def test_sanitize_name(raw: str, expected: str) -> None:
    assert sanitize_name(raw) == expected


def test_sanitize_name_truncates_overlong_names() -> None:
    text = "sword_" + "a" * 60
    assert sanitize_name(text) == "sword_" + "a" * 42


def test_scan_images_filters_suffix_and_hidden(tmp_path) -> None:
    (tmp_path / "a.png").touch()
    (tmp_path / "b.JPG").touch()
    (tmp_path / "c.txt").touch()
    (tmp_path / ".hidden.png").touch()
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "d.webp").touch()
    flat = {path.name for path in scan_images(tmp_path)}
    assert flat == {"a.png", "b.JPG"}
    recursive = {path.name for path in scan_images(tmp_path, recursive=True)}
    assert recursive == {"a.png", "b.JPG", "d.webp"}


def test_scan_images_missing_directory(tmp_path) -> None:
    with pytest.raises(NotADirectoryError):
        scan_images(tmp_path / "missing")


def test_plan_renames_appends_suffix_on_batch_conflict(tmp_path) -> None:
    first = tmp_path / "a.png"
    second = tmp_path / "b.png"
    first.touch()
    second.touch()
    ops = plan_renames({first: "Hero Icon", second: "hero icon"})
    assert [op.target.name for op in ops] == ["hero_icon.png", "hero_icon_02.png"]


def test_plan_renames_avoids_existing_file_on_disk(tmp_path) -> None:
    source = tmp_path / "a.png"
    source.touch()
    (tmp_path / "hero_icon.png").touch()
    ops = plan_renames({source: "hero icon"})
    assert ops[0].target.name == "hero_icon_02.png"


def test_plan_renames_skips_unchanged_names(tmp_path) -> None:
    source = tmp_path / "hero_icon.png"
    source.touch()
    assert plan_renames({source: "Hero Icon"}) == []


def test_plan_renames_preserves_extension_case_normalized(tmp_path) -> None:
    source = tmp_path / "a.JPG"
    source.touch()
    ops = plan_renames({source: "sword"})
    assert ops[0].target.name == "sword.jpg"


def test_apply_renames_writes_log_and_moves_files(tmp_path) -> None:
    source = tmp_path / "a.png"
    source.write_text("data", encoding="utf-8")
    target = tmp_path / "sword.png"
    log_path = apply_renames([RenameOp(source=source, target=target)], tmp_path)
    assert log_path is not None and log_path.is_file()
    assert not source.exists() and target.read_text(encoding="utf-8") == "data"
    payload = json.loads(log_path.read_text(encoding="utf-8"))
    assert payload["renames"] == [{"old": str(source), "new": str(target)}]


def test_apply_renames_without_ops_returns_none(tmp_path) -> None:
    assert apply_renames([], tmp_path) is None


def test_apply_renames_refuses_to_overwrite(tmp_path) -> None:
    source = tmp_path / "a.png"
    source.touch()
    target = tmp_path / "b.png"
    target.touch()
    with pytest.raises(FileExistsError):
        apply_renames([RenameOp(source=source, target=target)], tmp_path)
    assert source.exists() and target.exists()


def test_rollback_restores_original_names(tmp_path) -> None:
    first = tmp_path / "a.png"
    second = tmp_path / "b.png"
    first.write_text("1", encoding="utf-8")
    second.write_text("2", encoding="utf-8")
    ops = plan_renames({first: "sword", second: "shield"})
    log_path = apply_renames(ops, tmp_path)
    assert log_path is not None
    count = rollback(log_path)
    assert count == 2
    assert first.read_text(encoding="utf-8") == "1"
    assert second.read_text(encoding="utf-8") == "2"


def test_rollback_refuses_when_original_name_occupied(tmp_path) -> None:
    source = tmp_path / "a.png"
    source.touch()
    ops = plan_renames({source: "sword"})
    log_path = apply_renames(ops, tmp_path)
    assert log_path is not None
    source.touch()  # 原始文件名被其他文件占用
    with pytest.raises(FileExistsError):
        rollback(log_path)
    assert (tmp_path / "sword.png").exists()


def test_cli_dry_run_does_not_touch_files(tmp_path, monkeypatch, capsys) -> None:
    image = tmp_path / "IMG_0001.png"
    image.write_bytes(b"png")

    class StubIdentifier:
        def __init__(self, **kwargs) -> None:
            pass

        def identify(self, images, progress=None):
            from uisep_rename.vlm import IdentifyResult

            return IdentifyResult(proposals={images[0]: "Hero Sword"})

    monkeypatch.setattr(cli, "ImageIdentifier", StubIdentifier)
    exit_code = cli.main([str(tmp_path), "--dry-run"])
    assert exit_code == 0
    assert image.exists()
    assert "hero_sword.png" in capsys.readouterr().out
    assert not list(tmp_path.glob("rename-log-*.json"))


def test_cli_requires_root(tmp_path, capsys) -> None:
    assert cli.main([]) == 2
    assert "缺少图片目录" in capsys.readouterr().err
