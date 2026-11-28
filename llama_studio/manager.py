"""Model manager: several llama-server processes at once, with a
user-set load limit and a FIFO queue.

- One subprocess per loaded model, internal ports 8080, 8081, ...
- ``max_loaded_models`` caps loaded models; over-limit loads queue FIFO.
- Chat requests for a loading/queued model wait (bounded) instead of 429ing.
- Idle models auto-unload after ``idle_unload_minutes`` (0 = never).
- Live stats are read from each server's /slots + /metrics when available.
"""
from __future__ import annotations

import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import requests


@dataclass
class LoadedModel:
    filename: str
    port: int
    proc: object
    backend: str
    started_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    tokens_prompt: int = 0
    tokens_generated: int = 0


class ModelManager:
    def __init__(self, paths, model_store, config_store, binary_resolver=None):
        self.paths = paths
        self.models = model_store
        self.config = config_store
        # binary_resolver(paths, backend) -> Path; injectable for tests.
        self.binary_resolver = binary_resolver
        self.lock = threading.Lock()
        self.loaded: dict[str, LoadedModel] = {}
        self.queue: deque[str] = deque()  # filenames waiting for a slot
        self._next_port = 8080
        self._stop = threading.Event()
        self._watcher = threading.Thread(target=self._watch_loop, daemon=True)
        self._watcher.start()

    # -- internals -----------------------------------------------------
    def _binary(self, backend: str):
        if self.binary_resolver:
            return self.binary_resolver(self.paths, backend)
        from .backends import binary_path
        return binary_path(self.paths, backend)

    def _alloc_port(self) -> int:
        used = {m.port for m in self.loaded.values()}
        port = self._next_port
        while port in used:
            port += 1
        self._next_port = port + 1
        return port

    def _watch_loop(self):
        while not self._stop.is_set():
            try:
                self._sweep_idle()
                self._drain_queue()
            except Exception:
                pass
            self._stop.wait(5)

    def _sweep_idle(self):
        minutes = int(self.config.get("idle_unload_minutes") or 0)
        if minutes <= 0:
            return
        now = time.time()
        with self.lock:
            stale = [f for f, m in self.loaded.items()
                     if now - m.last_used > minutes * 60]
        for f in stale:
            self.unload(f)

    def _drain_queue(self):
        with self.lock:
            limit = int(self.config.get("max_loaded_models") or 3)
            while self.queue and len(self.loaded) < limit:
                nxt = self.queue.popleft()
                if nxt in self.loaded:
                    continue
                # Start outside the lock to avoid blocking status calls.
                threading.Thread(target=self._start, args=(nxt,), daemon=True).start()
                break

    # -- public API ----------------------------------------------------
    def status(self) -> dict:
        with self.lock:
            loaded = []
            for f, m in self.loaded.items():
                s = self._server_stats(m)
                loaded.append({
                    "filename": f, "port": m.port, "backend": m.backend,
                    "started_at": m.started_at, "last_used": m.last_used,
                    "tokens_prompt": m.tokens_prompt, "tokens_generated": m.tokens_generated,
                    "alive": m.proc.poll() is None if hasattr(m.proc, "poll") else True,
                    **s,
                })
            queued = list(self.queue)
            limit = int(self.config.get("max_loaded_models") or 3)
        return {"loaded": loaded, "queued": queued,
                "max_loaded_models": limit, "count": len(loaded)}

    def _server_stats(self, m: LoadedModel) -> dict:
        """Best-effort stats from llama-server; zeros when unavailable."""
        try:
            r = requests.get(f"http://127.0.0.1:{m.port}/slots", timeout=2)
            if r.ok:
                slots = r.json()
                if slots:
                    s = slots[0]
                    return {
                        "n_ctx": s.get("n_ctx", 0),
                        "n_ctx_used": s.get("n_ctx_used", 0),
                        "tokens_cached": s.get("n_tokens_cached", 0),
                        "is_processing": s.get("is_processing", False),
                    }
        except Exception:
            pass
        return {"n_ctx": 0, "n_ctx_used": 0, "tokens_cached": 0, "is_processing": False}

    def load(self, filename: str) -> dict:
        """Request a load. Returns {status: loaded|loading|queued}."""
        path = self.paths.models_dir / filename
        if not path.exists():
            return {"status": "error", "error": f"model file not found: {filename}"}
        with self.lock:
            if filename in self.loaded:
                return {"status": "loaded", "port": self.loaded[filename].port}
            if filename in self.queue:
                return {"status": "queued", "position": list(self.queue).index(filename) + 1}
            limit = int(self.config.get("max_loaded_models") or 3)
            if len(self.loaded) >= limit:
                self.queue.append(filename)
                return {"status": "queued", "position": len(self.queue)}
        threading.Thread(target=self._start, args=(filename,), daemon=True).start()
        return {"status": "loading"}

    def _start(self, filename: str):
        settings = self.models.get(filename)
        backend = self.config.get("backend") or "cpu"
        binary = self._binary(backend)
        if not binary or not binary.exists():
            return
        port = self._alloc_port()
        cmd = [str(binary), "--model", str(self.paths.models_dir / filename),
               "--port", str(port), "--host", "127.0.0.1",
               "--ctx-size", str(settings.get("n_ctx", 8192)),
               "--n-gpu-layers", str(settings.get("n_gpu_layers", -1)),
               "--batch-size", str(settings.get("n_batch", 512)),
               "--ubatch-size", str(settings.get("n_ubatch", 512)),
               "--temp", str(settings.get("temperature", 0.7)),
               "--top-p", str(settings.get("top_p", 0.95)),
               "--top-k", str(settings.get("top_k", 40)),
               "--repeat-penalty", str(settings.get("repeat_penalty", 1.1)),
               ]
        mmproj = (settings.get("vision") or {}).get("mmproj_file")
        if mmproj:
            cmd += ["--mmproj", str(self.paths.models_dir / mmproj)]
        if settings.get("embedding"):
            cmd.append("--embedding")
        if settings.get("flash_attn"):
            cmd.append("--flash-attn")
        # KV-cache quantization (default f16; q8_0 / q4_0 save VRAM).
        if settings.get("cache_type_k"):
            cmd += ["--cache-type-k", str(settings["cache_type_k"])]
        if settings.get("cache_type_v"):
            cmd += ["--cache-type-v", str(settings["cache_type_v"])]
        # Speculative decoding: small draft model proposes tokens, target verifies.
        spec = settings.get("speculative") or {}
        if spec.get("enabled") and spec.get("draft_model"):
            cmd += ["--draft-model", str(self.paths.models_dir / spec["draft_model"]),
                    "--draft-max", str(spec.get("draft_max", 16)),
                    "--draft-min", str(spec.get("draft_min", 5)),
                    "--draft-p-min", str(spec.get("draft_p_min", 0.9))]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            return
        with self.lock:
            self.loaded[filename] = LoadedModel(filename, port, proc, backend)
        # Wait for health, bounded.
        for _ in range(60):
            try:
                if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).ok:
                    break
            except Exception:
                pass
            if proc.poll() is not None:
                with self.lock:
                    self.loaded.pop(filename, None)
                return
            time.sleep(1)

    def unload(self, filename: str) -> dict:
        with self.lock:
            m = self.loaded.pop(filename, None)
            if filename in self.queue:
                self.queue.remove(filename)
        if not m:
            return {"status": "not_loaded"}
        try:
            m.proc.terminate()
            try:
                m.proc.wait(timeout=10)
            except Exception:
                m.proc.kill()
        except Exception:
            pass
        self._drain_queue()
        return {"status": "unloaded"}

    def touch(self, filename: str, prompt_tokens: int = 0, generated_tokens: int = 0):
        with self.lock:
            m = self.loaded.get(filename)
            if m:
                m.last_used = time.time()
                m.tokens_prompt += prompt_tokens
                m.tokens_generated += generated_tokens

    def wait_ready(self, filename: str, timeout: int = 180) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                if filename in self.loaded:
                    return True
            time.sleep(0.5)
        return filename in self.loaded

    def stop_all(self):
        self._stop.set()
        for f in list(self.loaded):
            self.unload(f)
