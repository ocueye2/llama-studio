"""Path resolution for LlamaStudio.

Lazy default: everything under one ``data/`` folder.
Every sub-path is overridable via env var or config, so a user can
split models onto a big drive while keeping settings elsewhere.
"""
from __future__ import annotations

import os
from pathlib import Path


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v else default


class Paths:
    def __init__(self, data_dir: str | Path | None = None,
                 models_dir: str | Path | None = None,
                 settings_dir: str | Path | None = None,
                 overrides: dict | None = None):
        overrides = overrides or {}
        self.data_dir = Path(
            data_dir or overrides.get("data_dir")
            or _env("DATA_DIR") or Path(__file__).resolve().parent.parent / "data"
        )
        self.models_dir = Path(
            models_dir or overrides.get("models_dir")
            or _env("MODELS_DIR") or self.data_dir / "models"
        )
        self.settings_dir = Path(
            settings_dir or overrides.get("settings_dir")
            or _env("SETTINGS_DIR") or self.data_dir / "settings"
        )
        self.downloads_dir = Path(
            overrides.get("downloads_dir") or _env("DOWNLOADS_DIR")
            or self.data_dir / "downloads"
        )
        self.llama_dir = Path(
            overrides.get("llama_dir") or _env("LLAMA_DIR")
            or self.data_dir / "llama-server"
        )
        self.chats_db = Path(
            overrides.get("chats_db") or _env("CHATS_DB")
            or self.data_dir / "chats.db"
        )

    @property
    def models_json(self) -> Path:
        return self.settings_dir / "models.json"

    @property
    def config_json(self) -> Path:
        return self.settings_dir / "config.json"

    def ensure(self) -> "Paths":
        for d in (self.data_dir, self.models_dir, self.settings_dir,
                  self.downloads_dir, self.llama_dir):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def as_dict(self) -> dict:
        return {
            "data_dir": str(self.data_dir),
            "models_dir": str(self.models_dir),
            "settings_dir": str(self.settings_dir),
            "downloads_dir": str(self.downloads_dir),
            "llama_dir": str(self.llama_dir),
            "chats_db": str(self.chats_db),
        }
