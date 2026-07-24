from __future__ import annotations

import os
import sys
from pathlib import Path

from platformdirs import user_config_dir, user_data_dir

APP_NAME = "UISeparator"


def source_root() -> Path:
    return Path(__file__).resolve().parents[2]


def bundle_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return source_root()


def resource_path(*parts: str) -> Path:
    bundled = bundle_root().joinpath("src", "uisep", "resources", *parts)
    if bundled.exists():
        return bundled
    return Path(__file__).resolve().parent.joinpath("resources", *parts)


def runtime_root() -> Path:
    # Deliberately no environment-variable or settings override: the desktop
    # application may only execute the runtime shipped inside its own bundle.
    return bundle_root() / "runtime"


def app_data_root() -> Path:
    override = os.getenv("UISEP_DATA_DIR")
    if override:
        root = Path(override).expanduser().resolve()
    elif getattr(sys, "frozen", False):
        portable = Path(sys.executable).resolve().parent / "data"
        root = portable if portable.parent.exists() else Path(user_data_dir(APP_NAME, roaming=False))
    else:
        root = source_root() / ".uisep-data"
    root.mkdir(parents=True, exist_ok=True)
    return root


def settings_path() -> Path:
    override = os.getenv("UISEP_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve() / "settings.json"
    return Path(user_config_dir(APP_NAME, roaming=False)) / "settings.json"


def legacy_settings_paths() -> tuple[Path, ...]:
    if os.getenv("UISEP_DATA_DIR"):
        return ()
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "data" / "settings.json")
    else:
        candidates.append(source_root() / ".uisep-data" / "settings.json")
    current = settings_path()
    return tuple(path for path in candidates if path != current)
