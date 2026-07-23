# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
import shutil

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

# PyInstaller exposes SPECPATH as the directory that contains this spec.
repo = Path(SPECPATH).parent

datas = [
    (str(repo / "src" / "uisep" / "resources"), "src/uisep/resources"),
    (str(repo / "README.md"), "."),
    (str(repo / "THIRD_PARTY_NOTICES.md"), "."),
]
datas += copy_metadata("pymatting")
binaries = []
hiddenimports = collect_submodules("psd_tools")

for package in ("photoshopapi",):
    try:
        package_datas, package_binaries, package_hidden = collect_all(package)
        datas += package_datas
        binaries += package_binaries
        hiddenimports += package_hidden
    except Exception:
        pass

a = Analysis(
    [str(repo / "src" / "uisep" / "app.py")],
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
    name="UISeparator",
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
    name="UISeparator",
)

# Keep the pinned llama.cpp tree byte-for-byte intact and out of Analysis.
# If it is listed as ordinary PyInstaller data, its CUDA DLLs are reclassified
# as application binaries and duplicated at the bundle root.
runtime_source = repo / "runtime" / "llama" / "win-x64-cuda12"
runtime_target = Path(DISTPATH) / "UISeparator" / "_internal" / "runtime" / "llama" / "win-x64-cuda12"
runtime_target.mkdir(parents=True, exist_ok=True)
shutil.copytree(runtime_source, runtime_target, dirs_exist_ok=True)

# Keep the user manual beside the executable so portable users can open it
# without browsing PyInstaller's internal dependency directory.
manual_source = repo / "docs" / "USER_GUIDE.md"
manual_target = Path(DISTPATH) / "UISeparator" / "使用说明.md"
shutil.copy2(manual_source, manual_target)
