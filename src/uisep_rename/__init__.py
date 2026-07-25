"""uisep_rename：独立的批量图片识别重命名工具。

复用 uisep 主程序的内置 Qwen3-VL（llama-server）识别图片内容，
将文件批量重命名为英文 snake_case，支持撤销日志与冲突自动追加序号。
"""

from uisep_rename.core import RenameOp, apply_renames, plan_renames, rollback, sanitize_name, scan_images

__version__ = "0.1.0"

__all__ = [
    "RenameOp",
    "apply_renames",
    "plan_renames",
    "rollback",
    "sanitize_name",
    "scan_images",
]
