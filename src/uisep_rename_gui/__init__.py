"""uisep_rename_gui：批量图片识别重命名工具的图形界面入口。

逻辑全部位于 `uisep_rename` 包，这里只提供 `python -m uisep_rename_gui` 启动方式，
与命令行入口 `python -m uisep_rename` 保持对称。
"""

from uisep_rename.gui import main

__all__ = ["main"]
