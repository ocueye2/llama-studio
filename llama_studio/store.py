"""Settings stores: global config + per-model settings.

Files live under ``data/settings/`` by default (see paths.py).
Per-model settings are keyed by GGUF filename, relative to MODELS_DIR.
"""
from __future__ import annotations

import json
import secrets
from pathlib import Path

DEFAULT_MODEL_SETTINGS = {
    "n_ctx": 8192,
    "n_gpu_layers": -1,
    "n_batch": 512,
    "n_ubatch": 512,
    "n_threads": 0,
    "flash_attn": False,
    "cache_type_k": "f16",
    "cache_type_v": "f16",
    "speculative": {"enabled": False, "draft_model": "", "draft_max": 16, "draft_min": 5, "draft_p_min": 0.9},
    "embedding": False,
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 40,
    "min_p": 0.05,
    "repeat_penalty": 1.1,
    "repeat_last_n": 64,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "seed": -1,
    "max_tokens": 1024,
    "stop": [],
    "system_prompt": "",
    "chat_template": "auto",
    "thinking": {"enabled": False, "effort": "medium", "show_thinking": True, "thinking_budget": 0},
    "tool_calling": {"enabled": True, "mode": "native"},
    "vision": {"enabled": False, "mmproj_file": ""},
    "jinja_template_file": "",
}

DEFAULT_CONFIG = {
    "backend": "cpu",
    "max_loaded_models": 3,
    "max_concurrent_requests": 4,
    "idle_unload_minutes": 30,
    "preload_last_model": True,
    "api_port": 1234,
    "web_port": 5000,
    "api_keys": [],
    "auto_update_llama": True,
    "auto_update_deps": False,
    "hf_token": "",
    "last_models": [],
}


def _load_json(path: Path, default: dict) -> dict:
    try:
        if path.exists():
            data = json.loads(path.read_text())
            if isinstance(data, dict):
                merged = dict(default)
                merged.update(data)
                return merged
    except Exception:
        pass
    return dict(default)


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


class ConfigStore:
    def __init__(self, paths):
        self.paths = paths
        self.data = _load_json(paths.config_json, DEFAULT_CONFIG)
        if not self.data.get("api_keys"):
            # First run: generate one key, show it once in the UI/logs.
            self.data["api_keys"] = [secrets.token_urlsafe(32)]
            self.save()
        else:
            self.save()

    def save(self):
        _save_json(self.paths.config_json, self.data)

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value
        self.save()

    def update(self, patch: dict):
        for k, v in patch.items():
            if k in DEFAULT_CONFIG:
                self.data[k] = v
        self.save()

    def rotate_key(self) -> str:
        key = secrets.token_urlsafe(32)
        self.data["api_keys"] = [key] + [k for k in self.data.get("api_keys", [])]
        self.save()
        return key

    def check_key(self, key: str) -> bool:
        return bool(key) and key in self.data.get("api_keys", [])


class ModelStore:
    """Per-model settings, keyed by GGUF filename."""

    def __init__(self, paths):
        self.paths = paths
        self.data: dict[str, dict] = {}
        if paths.models_json.exists():
            try:
                raw = json.loads(paths.models_json.read_text())
                if isinstance(raw, dict):
                    self.data = raw
            except Exception:
                self.data = {}

    def save(self):
        _save_json(self.paths.models_json, self.data)

    def get(self, filename: str) -> dict:
        merged = dict(DEFAULT_MODEL_SETTINGS)
        # Deep-merge nested dicts so old entries pick up new keys.
        saved = self.data.get(filename, {})
        for k, v in saved.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                nv = dict(merged[k])
                nv.update(v)
                merged[k] = nv
            else:
                merged[k] = v
        return merged

    def set(self, filename: str, patch: dict) -> dict:
        cur = self.get(filename)
        for k, v in patch.items():
            if k not in DEFAULT_MODEL_SETTINGS:
                continue
            if isinstance(v, dict) and isinstance(cur.get(k), dict):
                nv = dict(cur[k])
                nv.update(v)
                cur[k] = nv
            else:
                cur[k] = v
        self.data[filename] = cur
        self.save()
        return cur

    def remove(self, filename: str) -> None:
        self.data.pop(filename, None)
        self.save()

    def all(self) -> dict:
        return {k: self.get(k) for k in self.data}
