from __future__ import annotations

from pathlib import Path

from uisep.config import AppSettings, SettingsStore
from uisep.paths import settings_path


def test_settings_path_uses_global_user_config_directory(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("UISEP_DATA_DIR", raising=False)
    monkeypatch.setattr("uisep.paths.user_config_dir", lambda *_args, **_kwargs: str(tmp_path))

    assert settings_path() == tmp_path / "settings.json"


def test_settings_path_respects_explicit_data_override(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("UISEP_DATA_DIR", str(tmp_path))

    assert settings_path() == tmp_path / "settings.json"


def test_settings_store_migrates_legacy_settings(monkeypatch, tmp_path: Path) -> None:
    legacy = tmp_path / "portable" / "data" / "settings.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(
        AppSettings(comfy_url="http://127.0.0.1:9000", brush_size=41).model_dump_json(),
        encoding="utf-8",
    )
    global_path = tmp_path / "global" / "settings.json"
    monkeypatch.setattr("uisep.config.settings_path", lambda: global_path)
    monkeypatch.setattr("uisep.config.legacy_settings_paths", lambda: (legacy,))

    loaded = SettingsStore().load()

    assert loaded.comfy_url == "http://127.0.0.1:9000"
    assert loaded.brush_size == 41
    assert global_path.exists()
    assert SettingsStore(global_path).load() == loaded


def test_explicit_settings_path_does_not_migrate(monkeypatch, tmp_path: Path) -> None:
    legacy = tmp_path / "legacy.json"
    legacy.write_text(AppSettings(brush_size=99).model_dump_json(), encoding="utf-8")
    explicit = tmp_path / "explicit.json"
    monkeypatch.setattr("uisep.config.legacy_settings_paths", lambda: (legacy,))

    loaded = SettingsStore(explicit).load()

    assert loaded == AppSettings()
    assert not explicit.exists()
