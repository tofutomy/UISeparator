"""批量图片识别重命名的纯逻辑层：扫描、命名清洗、重命名计划、执行与回滚。

不依赖 Qt 与模型运行时，便于单元测试。源图始终保持只读。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_STEM_LENGTH = 48
FALLBACK_STEM = "image"


@dataclass(frozen=True, slots=True)
class RenameOp:
    source: Path
    target: Path


def scan_images(root: Path, recursive: bool = False) -> list[Path]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"目录不存在：{root}")
    iterator = root.rglob("*") if recursive else root.glob("*")
    return sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and not path.name.startswith(".")
    )


def sanitize_name(raw: str) -> str:
    """把模型输出的名称清洗为小写 ASCII snake_case，长度受限，空结果回退。"""
    text = raw.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if len(text) > MAX_STEM_LENGTH:
        text = text[:MAX_STEM_LENGTH].rstrip("_")
    return text or FALLBACK_STEM


def plan_renames(proposals: dict[Path, str]) -> list[RenameOp]:
    """根据 图片路径→期望名称 生成重命名计划。

    同名冲突（批次内部或磁盘上已存在的文件）一律追加 _02、_03 … 后缀，
    绝不覆盖已有文件；期望名与现名一致的条目直接跳过。
    """
    taken: set[Path] = set()
    ops: list[RenameOp] = []
    for source in sorted(proposals):
        stem = sanitize_name(proposals[source])
        if source.stem == stem:
            continue
        candidate = source.with_name(f"{stem}{source.suffix.lower()}")
        index = 2
        while (candidate.exists() and candidate != source) or candidate in taken:
            candidate = source.with_name(f"{stem}_{index:02d}{source.suffix.lower()}")
            index += 1
        taken.add(candidate)
        ops.append(RenameOp(source=source, target=candidate))
    return ops


def apply_renames(ops: list[RenameOp], log_dir: Path) -> Path | None:
    """执行重命名并写入撤销日志，返回日志路径；无操作时返回 None。"""
    if not ops:
        return None
    for op in ops:
        if not op.source.is_file():
            raise FileNotFoundError(f"源文件不存在：{op.source}")
        if op.target.exists():
            raise FileExistsError(f"目标已存在，拒绝覆盖：{op.target}")
    for op in ops:
        op.source.rename(op.target)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    log_path = log_dir / f"rename-log-{stamp}.json"
    payload = {
        "created_at": datetime.now(UTC).isoformat(),
        "renames": [{"old": str(op.source), "new": str(op.target)} for op in ops],
    }
    log_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return log_path


def rollback(log_path: Path) -> int:
    """按撤销日志逆序还原文件名，返回还原数量；任何冲突都会报错且不覆盖。"""
    payload = json.loads(log_path.read_text(encoding="utf-8"))
    entries = payload.get("renames")
    if not isinstance(entries, list):
        raise ValueError(f"撤销日志格式不正确：{log_path}")
    pairs = [(Path(item["new"]), Path(item["old"])) for item in reversed(entries)]
    for current, original in pairs:
        if not current.is_file():
            raise FileNotFoundError(f"待还原文件不存在：{current}")
        if original.exists():
            raise FileExistsError(f"原始文件名已被占用，拒绝覆盖：{original}")
    for current, original in pairs:
        current.rename(original)
    return len(pairs)
