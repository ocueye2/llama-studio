import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llama_studio.paths import Paths
from llama_studio.store import ConfigStore, ModelStore, DEFAULT_MODEL_SETTINGS


def test_paths_default_single_data_folder(tmp_path):
    p = Paths(data_dir=tmp_path / "data").ensure()
    assert p.models_dir == tmp_path / "data" / "models"
    assert p.settings_dir == tmp_path / "data" / "settings"
    assert p.models_json == tmp_path / "data" / "settings" / "models.json"


def test_paths_split_override(tmp_path):
    p = Paths(data_dir=tmp_path / "data", models_dir=tmp_path / "big" / "models")
    assert p.models_dir == tmp_path / "big" / "models"
    assert p.settings_dir == tmp_path / "data" / "settings"


def test_model_settings_defaults_and_speculative(tmp_path):
    p = Paths(data_dir=tmp_path / "data").ensure()
    ms = ModelStore(p)
    s = ms.get("foo.gguf")
    assert s["n_ctx"] == 8192
    assert s["cache_type_k"] == "f16"
    assert s["speculative"]["enabled"] is False
    assert s["speculative"]["draft_max"] == 16
    ms.set("foo.gguf", {"n_ctx": 32768, "speculative": {"enabled": True, "draft_model": "draft.gguf"}})
    s2 = ms.get("foo.gguf")
    assert s2["n_ctx"] == 32768
    assert s2["speculative"]["draft_model"] == "draft.gguf"
    assert s2["speculative"]["draft_max"] == 16  # untouched nested key survives


def test_config_generates_api_key(tmp_path):
    p = Paths(data_dir=tmp_path / "data").ensure()
    c = ConfigStore(p)
    assert len(c.get("api_keys")) >= 1
    assert c.check_key(c.get("api_keys")[0])
    assert not c.check_key("nope")
    assert c.get("max_loaded_models") == 3
    assert c.get("api_port") == 1234
