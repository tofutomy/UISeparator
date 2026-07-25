"""命令行入口：批量识别图片内容并重命名，支持 dry-run 预览与撤销回滚。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from uisep_rename.core import apply_renames, plan_renames, rollback, scan_images
from uisep_rename.vlm import ImageIdentifier


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="uisep-rename",
        description="使用内置 Qwen3-VL 批量识别图片内容并重命名为英文 snake_case。",
    )
    parser.add_argument("root", nargs="?", type=Path, help="图片目录")
    parser.add_argument("--recursive", action="store_true", help="递归处理子目录")
    parser.add_argument("--model-root", type=Path, default=None, help="模型根目录（默认读取主程序设置）")
    parser.add_argument("--model", type=Path, default=None, help="Qwen3-VL GGUF 路径（与 --mmproj 搭配）")
    parser.add_argument("--mmproj", type=Path, default=None, help="Qwen3-VL mmproj 路径")
    parser.add_argument("--dry-run", action="store_true", help="只打印 旧名→新名 映射，不改动文件")
    parser.add_argument("--undo", type=Path, default=None, metavar="LOG", help="按撤销日志回滚整批重命名")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.undo:
        try:
            count = rollback(args.undo)
        except (OSError, ValueError) as error:
            print(f"回滚失败：{error}", file=sys.stderr)
            return 1
        print(f"已还原 {count} 个文件。")
        return 0
    if args.root is None:
        print("错误：缺少图片目录（或使用 --undo 回滚）。", file=sys.stderr)
        return 2
    if (args.model is None) != (args.mmproj is None):
        print("错误：--model 与 --mmproj 必须同时提供。", file=sys.stderr)
        return 2
    try:
        images = scan_images(args.root, args.recursive)
    except NotADirectoryError as error:
        print(f"错误：{error}", file=sys.stderr)
        return 2
    if not images:
        print("目录中没有可处理的图片。")
        return 0
    identifier = ImageIdentifier(
        model_root=args.model_root,
        model=args.model,
        mmproj=args.mmproj,
    )
    try:
        result = identifier.identify(images, progress=lambda text, _: print(text))
    except (OSError, RuntimeError) as error:
        print(f"识别失败：{error}", file=sys.stderr)
        return 1
    for warning in result.warnings:
        print(f"警告：{warning}", file=sys.stderr)
    ops = plan_renames(result.proposals)
    if not ops:
        print("没有需要重命名的文件。")
        return 0
    print(f"\n共 {len(ops)} 个文件待重命名：")
    for op in ops:
        print(f"  {op.source.name} -> {op.target.name}")
    if args.dry_run:
        print("\ndry-run：未改动任何文件。")
        return 0
    try:
        log_path = apply_renames(ops, args.root.expanduser().resolve())
    except OSError as error:
        print(f"重命名失败：{error}", file=sys.stderr)
        return 1
    print(f"\n完成。撤销日志：{log_path}")
    print("如需回滚：uisep-rename --undo " + str(log_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
