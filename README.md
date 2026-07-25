# UI Separator 游戏美术资源工具集

面向游戏美术的 Windows 桌面工具集，包含两个独立工具：

- **UI Separator（主程序）**：把扁平 UI 效果图保存为可编辑的 `.uisep` 工程，并提供
  图层、透明掩码、OCR 文本、SAM 2.1 全量分割、SAM 3.1 提示精修、Qwen 背景/元素补全、
  PSD 及游戏布局 JSON 导出。
- **UI Renamer（批量图片重命名）**：复用内置 Qwen3-VL 批量识别图片内容，把素材文件
  重命名为英文 snake_case，支持撤销日志与冲突自动追加序号。

## 使用说明

- [UI Separator 完整中文使用说明书](docs/USER_GUIDE.md)
- [UIRenamer 批量图片重命名工具使用说明书](docs/RENAME_GUIDE.md)

## 当前能力

- 新建、打开和自动保存 `.uisep` 工程。
- OpenGL 加速画布、缩放/平移、框选、画笔与橡皮掩码编辑。
- 图层树、显隐、锁定、顺序、透明度、混合模式和九宫格元数据。
- 全量和混合模式使用官方 `facebook/sam2.1-hiera-large` 密集点与多裁剪自动掩码；不依赖
  ComfyUI 自定义节点，SAM 3.1 只补充分割未匹配候选并负责框/正负点修正。
- 无模型时自动回退本地图像算法；模型齐全后使用 Qwen3-VL、SAM 2.1 和 SAM 3.1 完成
  当前可见元素的粗拆。Qwen-Image-Layered 保留为实验能力，默认自动拆分不调用。
- 自动连接或启动本地 ComfyUI，也可连接远程 ComfyUI。
- 项目内置 `llama-server` 运行时，用户无需配置外部可执行文件。
- 导出透明 PNG、`ui-layout.json`、质量报告和分层 PSD；PhotoshopAPI 可用时输出真实文字层。

## 开发运行

```powershell
python -m pip install -e ".[dev,psd]"
python -m uisep
```

OCR 是可选依赖：

```powershell
python -m pip install -e ".[ocr]"
```

### 批量图片重命名工具

独立的 `uisep_rename` 包复用内置 Qwen3-VL 识别图片内容，把文件批量重命名为
英文 snake_case（如 `hero_icon_sword.png`）。重名自动追加序号，绝不覆盖已有文件；
每次执行都会写入 `rename-log-*.json` 撤销日志。

```powershell
python -m uisep_rename <图片目录> --dry-run   # 只预览 旧名→新名 映射
python -m uisep_rename <图片目录>             # 执行重命名并写撤销日志
python -m uisep_rename --undo <撤销日志路径>   # 回滚整批重命名
python -m uisep_rename_gui                    # 图形界面（开发运行）
```

模型根目录默认读取主程序设置，也可用 `--model-root` 或 `--model`/`--mmproj` 覆盖。
`python -m pip install -e .` 后还可使用 `uisep-rename` 与 `uisep-rename-gui` 命令；
`scripts/build_portable.ps1` 会同时把该工具打包为 `dist/UIRenamer/UIRenamer.exe`。

从源码运行且不复用 ComfyUI 的 GPU Python 时，可安装直接推理依赖：

```powershell
python -m pip install -e ".[sam2]"
```

首次构建便携包前获取内置 llama.cpp 运行时：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/fetch_llama_runtime.ps1
powershell -ExecutionPolicy Bypass -File scripts/build_portable.ps1 -Clean
```

`build_portable.ps1` 依次构建主程序（`packaging/uisep.spec` → `dist/UISeparator/`）和
批量重命名工具（`packaging/uisep_rename.spec` → `dist/UIRenamer/`），并分别校验内置运行时。
只需构建其中一个工具时加 `-Tool` 参数：

```powershell
.\scripts\build_portable.ps1 -Tool UISeparator -Clean   # 只构建主程序
.\scripts\build_portable.ps1 -Tool UIRenamer -Clean     # 只构建批量重命名工具
```

模型根目录默认指向 `I:\Stable diffusion\ComfyUI-aki-v3\ComfyUI\models`，可在设置中修改。
SAM 2.1 权重由模型管理器安装到 `checkpoints/sam2.1-hiera-large/`。便携 EXE 默认只复用
本地 ComfyUI 发行版的 CUDA Python 运行时，模型权重不会复制进应用目录。
若该发行版缺少 Transformers，运行
`.\scripts\prepare_sam2_runtime.ps1 -ComfyRoot "<ComfyUI目录>"` 完成检测和补装。

## 安全与数据边界

- 本地服务只监听 `127.0.0.1`。
- llama-server 使用每次运行随机生成的 API key。
- 原始图像保持只读；生成结果和掩码采用新版本保存。
- 远程 ComfyUI 只有在用户显式选择后才会收到素材。
