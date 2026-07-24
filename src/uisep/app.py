from __future__ import annotations

import faulthandler
import importlib
import sys
import traceback
from datetime import UTC, datetime
from typing import TextIO

from PySide6.QtCore import QCoreApplication, Qt, QTimer
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from uisep.paths import app_data_root
from uisep.ui.main_window import MainWindow

_CRASH_STREAM: TextIO | None = None


def _install_crash_logging() -> None:
    global _CRASH_STREAM
    log_dir = app_data_root() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    _CRASH_STREAM = (log_dir / "crash-native.log").open("a", encoding="utf-8")
    try:
        faulthandler.enable(_CRASH_STREAM, all_threads=True)
    except (OSError, RuntimeError):
        pass
    original_hook = sys.excepthook

    def exception_hook(exc_type, exc_value, exc_traceback) -> None:
        try:
            with (log_dir / "crash-python.log").open("a", encoding="utf-8") as stream:
                stream.write(f"\n[{datetime.now(UTC).isoformat()}]\n")
                traceback.print_exception(exc_type, exc_value, exc_traceback, file=stream)
        except OSError:
            pass
        original_hook(exc_type, exc_value, exc_traceback)

    sys.excepthook = exception_hook


def _palette() -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#20232d"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#e9edf5"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#171a22"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#222632"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#282d3a"))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#e9edf5"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#2a2f3c"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#f1f4fa"))
    palette.setColor(QPalette.ColorRole.BrightText, QColor("#ff5b6e"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#267fb5"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#7f899c"))
    return palette


def main() -> int:
    smoke_test = "--smoke-test" in sys.argv
    _install_crash_logging()
    QCoreApplication.setApplicationName("UI Separator")
    QCoreApplication.setOrganizationName("UISeparator")
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setPalette(_palette())
    app.setStyleSheet(
        "QToolBar { spacing: 5px; padding: 4px; }"
        "QToolBar QLabel { padding-left: 5px; color: #aeb8ca; }"
        "QToolButton { padding: 4px 7px; }"
        "QToolButton:checked {"
        " background: #267fb5; border: 1px solid #65c2f2; border-radius: 3px;"
        "}"
        "QDockWidget::title { padding: 6px; }"
        "QPushButton { padding: 5px 10px; }"
        "QTreeWidget, QListWidget { border: 1px solid #333a49; }"
    )
    window = MainWindow()
    window.show()
    if smoke_test:
        for index, module in enumerate(
            ("photoshopapi", "psd_tools", "pymatting", "websockets.sync.client"), start=1
        ):
            try:
                importlib.import_module(module)
            except Exception:
                (app_data_root() / "smoke-error.txt").write_text(
                    f"Module: {module}\n\n{traceback.format_exc()}", encoding="utf-8"
                )
                window.close()
                return 40 + index
        if not window.llama_runtime.validate().available:
            window.close()
            return 3
        QTimer.singleShot(1200, window.close)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
