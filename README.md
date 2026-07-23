# UI Separator

UI Separator 是一个面向游戏美术的 Windows 桌面工具。它把扁平 UI 效果图保存为可编辑的
`.uisep` 工程，并提供图层、透明掩码、OCR 文本、SAM 3.1 精修、Qwen 分层/补全、PSD 及
游戏布局 JSON 导出。

## 使用说明

- [完整中文使用说明书](docs/USER_GUIDE.md)

## 当前能力

- 新建、打开和自动保存 `.uisep` 工程。
- OpenGL 加速画布、缩放/平移、框选、画笔与橡皮掩码编辑。
- 图层树、显隐、锁定、顺序、透明度、混合模式和九宫格元数据。
- 无模型时使用本地图像算法生成可编辑候选；模型齐全后启用 Qwen3-VL、SAM 3.1、
  Qwen-Image-Layered 和 Qwen inpainting。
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

首次构建便携包前获取内置 llama.cpp 运行时：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/fetch_llama_runtime.ps1
python -m PyInstaller packaging/uisep.spec --noconfirm
```

模型根目录默认指向 `I:\Stable diffusion\ComfyUI-aki-v3\ComfyUI\models`，可在设置中修改。
模型权重不会复制进应用目录。

## 安全与数据边界

- 本地服务只监听 `127.0.0.1`。
- llama-server 使用每次运行随机生成的 API key。
- 原始图像保持只读；生成结果和掩码采用新版本保存。
- 远程 ComfyUI 只有在用户显式选择后才会收到素材。
