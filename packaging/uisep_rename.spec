# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
import shutil

# PyInstaller exposes SPECPATH as the directory that contains this spec.
repo = Path(SPECPATH).parent

datas = [
    (str(repo / "README.md"), "."),
    (str(repo / "THIRD_PARTY_NOTICES.md"), "."),
]
binaries = []
hiddenimports = []

a = Analysis(
    [str(repo / "src" / "uisep_rename_gui" / "__main__.py")],
    pathex=[str(repo / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch", "torchvision", "torchaudio", "tensorflow", "paddle", "paddleocr",
        "transformers", "tokenizers", "accelerate", "diffusers", "datasets", "evaluate",
        "pandas", "pyarrow", "sklearn", "skimage", "matplotlib", "IPython", "jedi",
        "pytest", "coverage", "tkinter", "_tkinter", "pygame", "yt_dlp", "openai", "mcp",
        "fastapi", "starlette", "uvicorn", "aiohttp", "altair", "lxml", "bs4", "pydub",
        "soundfile", "tiktoken", "curl_cffi", "win32com", "pythoncom", "Pythonwin",
        "psd_tools", "photoshopapi", "cv2", "numpy", "pymatting",
    ],
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="UIRenamer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="UIRenamer",
)

# Keep the pinned llama.cpp tree byte-for-byte intact and out of Analysis.
# If it is listed as ordinary PyInstaller data, its CUDA DLLs are reclassified
# as application binaries and duplicated at the bundle root.
runtime_source = repo / "runtime" / "llama" / "win-x64-cuda12"
runtime_target = Path(DISTPATH) / "UIRenamer" / "_internal" / "runtime" / "llama" / "win-x64-cuda12"
runtime_target.mkdir(parents=True, exist_ok=True)
shutil.copytree(runtime_source, runtime_target, dirs_exist_ok=True)

# Keep the tool manual beside the executable so portable users can open it
# without browsing PyInstaller's internal dependency directory.
manual_source = repo / "docs" / "RENAME_GUIDE.md"
manual_target = Path(DISTPATH) / "UIRenamer" / "使用说明.md"
shutil.copy2(manual_source, manual_target)
