# Repository Guidelines

## 项目结构与模块职责

项目定位为游戏美术资源工具集，包含 UI Separator 主程序与 UIRenamer 批量图片重命名工具。

应用代码位于 `src/uisep/`：`domain/` 管理 `.uisep` 工程与数据模型，`core/` 放置图像算法，`services/` 负责模型、ComfyUI 和 llama-server，`ui/` 实现 PySide6 界面，`exporting/` 输出 PSD、PNG 与 JSON，`resources/` 保存模型清单。`src/uisep_rename/` 是独立的批量图片识别重命名工具（CLI 与简易 GUI），复用 `uisep` 的 `LlamaRuntimeManager` 与 `ModelRegistry`，禁止反向依赖；`src/uisep_rename_gui/` 只提供 `python -m uisep_rename_gui` 图形界面入口，不含逻辑。测试位于 `tests/`；便携版配置和维护脚本分别位于 `packaging/`（`uisep.spec` 构建主程序，`uisep_rename.spec` 构建 UIRenamer）、`scripts/`。`runtime/llama/win-x64-cuda12/` 只保存固定版本运行时及其许可、哈希清单，不要提交模型权重。

## 图像处理流程与技术方案

```mermaid
flowchart TD
    A["导入效果图与参考图<br/>Pillow：sRGB 8-bit<br/>OpenCV：特征配准/单应性"] --> B["结构识别<br/>PP-OCRv6：中英文文字<br/>Qwen3-VL：组件、层级、遮挡"]
    A --> C["可见区域全量掩码<br/>SAM 2.1：密集点、多裁剪"]
    B --> D["粗拆候选融合<br/>语义框、OCR、SAM2 掩码"]
    C --> D
    D --> E["补充分割与 Alpha 精修<br/>SAM 3.1、BiRefNet、Matting"]
    E --> F["人工精修<br/>PySide6 QGraphicsView<br/>OpenGL 画布、非破坏性掩码"]
    F --> G{"是否需要补全"}
    G -->|背景| H["Qwen-Image-2512 FP8<br/>InstantX Inpainting ControlNet"]
    G -->|遮挡元素| I["Qwen-Image-Edit-2511<br/>局部掩码与版本化候选"]
    G -->|否| J["重合成与质量检查<br/>误差热图、冲突、低置信度"]
    H --> J
    I --> J
    J --> K["导出<br/>PhotoshopAPI：分层 PSD<br/>透明 PNG、布局 JSON、报告"]
```

初版自动拆分只粗略拆分当前可见元素，不推断真实原始分层或隐藏内容。Qwen-Image-Layered
保留为实验代码，默认自动拆分不得调用。所有 ComfyUI 调用通过 `ComfyUIBackend` 统一提交、
监听、取消和释放显存。Qwen3-VL 仅使用项目内置 llama-server；模型分析结束后应立即释放显存。

## 开发、测试与构建命令

使用 Python 3.12，在仓库根目录执行：

```powershell
python -m pip install -e ".[dev,psd]"   # 开发及 PSD 依赖
python -m pip install -e ".[ocr]"       # 可选 OCR 运行库
python -m uisep                          # 从源码启动
python -m uisep_rename_gui               # 启动批量重命名工具 GUI
python -m uisep_rename <目录> --dry-run   # 批量重命名工具 CLI
python -m ruff check src tests           # 代码规范检查
python -m pytest -q                      # 完整自动化测试
powershell -ExecutionPolicy Bypass -File .\scripts\build_portable.ps1 -Clean #打包
.\scripts\build_portable.ps1 -SkipRuntimeFetch -Clean
.\scripts\build_portable.ps1 -Tool UIRenamer -Clean   # 只构建批量重命名工具（也可用 UISeparator）
```

首次打包前运行 `scripts/fetch_llama_runtime.ps1` 获取并校验固定版本 llama.cpp。

## 编码与测试规范

使用四空格缩进、完整类型标注和 `pathlib.Path`。函数及模块使用 `snake_case`，类使用 `PascalCase`，常量使用 `UPPER_SNAKE_CASE`。Ruff 检查 `E/F/I/UP/B`，行宽为 110。耗时任务不得阻塞 UI 线程，源图必须保持只读。

测试使用 pytest 与 pytest-qt，文件命名为 `test_*.py`。每个缺陷修复必须增加回归测试；默认测试应模拟网络和模型边界，真实 GPU/ComfyUI 验证作为显式诊断执行。

## 提交、评审与安全

当前检出目录没有可读 Git 历史，提交信息采用 Conventional Commits，例如 `fix: 安全结束任务线程`。PR 需说明用户可见变化、验证命令、模型或运行时清单变更；界面修改应附截图。禁止提交 API Key、模型、生成工程、`build/` 或 `dist/`。保持服务仅监听回环地址，并维护内置 llama-server、下载地址、SHA256 与许可证约束。
