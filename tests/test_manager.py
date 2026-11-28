import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llama_studio.paths import Paths
from llama_studio.store import ConfigStore, ModelStore
from llama_studio.manager import ModelManager


class FakeProc:
    def __init__(self): self._rc = None
    def poll(self): return self._rc
    def terminate(self): self._rc = 0
    def wait(self, timeout=None): return 0
    def kill(self): self._rc = -9


def _mgr(tmp_path, max_loaded=2):
    p = Paths(data_dir=tmp_path / "data").ensure()
    cfg = ConfigStore(p); cfg.set("max_loaded_models", max_loaded); cfg.set("idle_unload_minutes", 0)
    ms = ModelStore(p)
    # Fake binary resolver: no real llama-server needed for queue logic.
    mgr = ModelManager(p, ms, cfg, binary_resolver=lambda paths, b: Path("/bin/true"))
    return p, mgr


def test_queue_when_at_limit(tmp_path):
    p, mgr = _mgr(tmp_path, max_loaded=1)
    try:
        for name in ("a.gguf", "b.gguf"):
            (p.models_dir / name).write_bytes(b"x")
        # Simulate a loaded model without starting a process.
        from llama_studio.manager import LoadedModel
        with mgr.lock:
            mgr.loaded["a.gguf"] = LoadedModel("a.gguf", 8080, FakeProc(), "cpu")
        r = mgr.load("b.gguf")
        assert r["status"] == "queued"
        assert mgr.status()["queued"] == ["b.gguf"]
        assert mgr.unload("a.gguf")["status"] == "unloaded"
    finally:
        mgr.stop_all()


def test_load_missing_file_errors(tmp_path):
    p, mgr = _mgr(tmp_path)
    try:
        assert mgr.load("nope.gguf")["status"] == "error"
    finally:
        mgr.stop_all()


def test_backends_list_and_prereq(tmp_path):
    from llama_studio import backends
    p = Paths(data_dir=tmp_path / "data").ensure()
    lst = backends.list_backends(p)
    assert [b["name"] for b in lst] == ["cpu", "cuda", "vulkan"]
    assert lst[0]["prerequisite"]["ok"] is True  # CPU needs nothing
    assert backends.pick_asset({"assets": [
        {"name": "llama-b1-bin-ubuntu-x64.zip", "browser_download_url": "https://x/cpu.zip"},
        {"name": "llama-b1-bin-ubuntu-cuda-12.4-x64.zip", "browser_download_url": "https://x/cuda.zip"},
        {"name": "llama-b1-bin-ubuntu-vulkan-x64.zip", "browser_download_url": "https://x/vk.zip"},
    ]}, "cuda")["name"].endswith("cuda-12.4-x64.zip")
