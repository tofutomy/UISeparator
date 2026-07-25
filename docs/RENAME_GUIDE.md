# UIRenamer 批量图片重命名工具使用说明书

UIRenamer 是游戏美术资源工具集中的独立工具，复用内置 Qwen3-VL 识别图片内容，把素材文件批量重命名为英文 snake_case（如 `hero_icon_sword.png`）。它与 UI Separator 主程序共用模型目录和内置 llama-server 运行时，识别结束后会自动释放显存。

## 1. 图形界面

- 便携版运行 `UIRenamer.exe`；源码开发运行 `python -m uisep_rename_gui`。
- 操作流程：选择图片目录（可勾选递归子目录）→ 点击“开始识别”→ 在表格中核对 原文件名 / 新文件名 / 状态 → 点击“确认重命名”。
- 识别失败的文件保留原名并在状态列标注，不会中断整批。

## 2. 命令行

```powershell
python -m uisep_rename <图片目录> --dry-run   # 只预览 旧名→新名 映射，不改动文件
python -m uisep_rename <图片目录>             # 执行重命名并写撤销日志
python -m uisep_rename --undo <撤销日志路径>   # 回滚整批重命名
```

模型根目录默认读取主程序设置，可用 `--model-root` 或 `--model`/`--mmproj` 显式覆盖。

## 3. 安全机制

- 每次真实重命名都会在目标目录写入 `rename-log-*.json` 撤销日志；图形界面通过“撤销重命名…”选择日志回滚，命令行使用 `--undo`。
- 新文件名与已有文件或同批结果冲突时自动追加 `_02`、`_03` 序号，任何情况下都不会覆盖已有文件；回滚时原始文件名被占用会报错中止。
- 支持 png / jpg / jpeg / webp / bmp；源图始终保持只读。
