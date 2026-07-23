from __future__ import annotations

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QVBoxLayout

from uisep.paths import runtime_root
from uisep.services.llama_runtime import LlamaRuntimeManager


class AboutDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("关于 UI Separator")
        self.resize(720, 540)
        layout = QVBoxLayout(self)
        status = LlamaRuntimeManager().validate(verify_hashes=False)
        title = QLabel(
            f"<h2>UI Separator</h2>"
            f"<p>SAM 3.1 游戏 UI 拆分与生成式补全工具</p>"
            f"<p>内置 llama.cpp：{status.version} · {'可用' if status.available else '未就绪'}</p>"
        )
        title.setWordWrap(True)
        layout.addWidget(title)
        notices = QPlainTextEdit()
        notices.setReadOnly(True)
        license_path = runtime_root() / "llama" / "win-x64-cuda12" / "LICENSE"
        license_text = (
            license_path.read_text(encoding="utf-8") if license_path.exists() else "llama.cpp LICENSE 未找到"
        )
        notices.setPlainText(
            "第三方组件\n============\n\n"
            "llama.cpp（MIT License）\n\n"
            + license_text
            + "\n\n模型权重不随应用分发，各模型许可与来源会在下载确认页单独显示。"
        )
        layout.addWidget(notices, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.clicked.connect(self.accept)
        layout.addWidget(buttons)
