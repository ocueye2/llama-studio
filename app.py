"""LlamaStudio v1 — Flask app: Web UI + OpenAI-compatible API on llama.cpp.

Run:  python app.py   (web :5000, OpenAI API :1234 — same app, two ports
       via threaded servers; or set WEB_PORT / API_PORT)
Docker: see docker-compose.yml — data/ is the single volume.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path

import requests
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from llama_studio import __version__
from llama_studio import backends as backend_mod
from llama_studio import hf as hf_mod
from llama_studio import updater as updater_mod
from llama_studio.manager import ModelManager
from llama_studio.paths import Paths
from llama_studio.store import ConfigStore, ModelStore

paths = Paths().ensure()
config = ConfigStore(paths)
models_store = ModelStore(paths)
manager = ModelManager(paths, models_store, config)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["JSON_SORT_KEYS"] = False

# -- background jobs (HF downloads, backend installs, quantize) ----------
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
hf_jobs: dict[str, hf_mod.DownloadJob] = {}

request_sem = threading.Semaphore(int(config.get("max_concurrent_requests") or 4))


def require_auth():
    """Bearer API key required for /v1/* and /api/* (except /health)."""
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return jsonify({"error": "missing Authorization: Bearer <api-key>"}), 401
    if not config.check_key(auth[7:].strip()):
        return jsonify({"error": "invalid api key"}), 401
    return None


@app.before_request
def _auth_gate():
    if request.path.startswith(("/v1/", "/api/")) and request.path not in ("/health", "/api/health"):
        # /api/config GET on first run is still key-gated; the key is shown
        # in the server log on first start so the user can paste it in the UI.
        err = require_auth()
        if err:
            return err


# -- pages / health ------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", version=__version__)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "version": __version__,
                    "loaded": len(manager.loaded), "queued": len(manager.queue)})


# -- OpenAI-compatible API (port 1234 by default, same Flask app) --------
def _local_models():
    out = []
    for p in sorted(paths.models_dir.glob("*.gguf")):
        st = models_store.get(p.name)
        out.append({"id": p.stem, "object": "model", "created": int(p.stat().st_mtime),
                    "owned_by": "llama-studio", "filename": p.name,
                    "size_bytes": p.stat().st_size,
                    "loaded": p.name in manager.loaded,
                    "vision": bool((st.get("vision") or {}).get("enabled")),
                    "thinking": bool((st.get("thinking") or {}).get("enabled"))})
    return out


@app.route("/v1/models")
def v1_models():
    return jsonify({"object": "list", "data": _local_models()})


@app.route("/v1/models/<model_id>")
def v1_model(model_id):
    for m in _local_models():
        if m["id"] == model_id or m["filename"] == model_id:
            return jsonify(m)
    return jsonify({"error": "model not found"}), 404


def _resolve_model(body: dict):
    """Return (filename, loaded_entry) for a requested model id, loading it
    (via the queue) if needed. Returns (None, error_response)."""
    wanted = body.get("model", "")
    filename = None
    for m in _local_models():
        if m["id"] == wanted or m["filename"] == wanted:
            filename = m["filename"]
            break
    if not filename:
        if manager.loaded:
            filename = next(iter(manager.loaded))
        else:
            return None, (jsonify({"error": f"model not found: {wanted}"}), 404)
    if filename not in manager.loaded:
        res = manager.load(filename)
        if res.get("status") == "error":
            return None, (jsonify(res), 503)
        if not manager.wait_ready(filename, timeout=180):
            return None, (jsonify({"error": "model load timed out / queued", "queue": list(manager.queue)}), 503)
    return filename, manager.loaded[filename]


def _proxy_chat(body: dict, stream: bool):
    filename, entry = _resolve_model(body)
    if filename is None:
        return entry
    port = entry.port
    # Inject per-model defaults only when the client didn't set them.
    settings = models_store.get(filename)
    for k, sk in (("temperature", "temperature"), ("top_p", "top_p"),
                  ("top_k", "top_k"), ("max_tokens", "max_tokens")):
        if k not in body and settings.get(sk) is not None:
            body[k] = settings[sk]
    # Thinking: map effort -> reasoning_effort for servers that accept it.
    thinking = settings.get("thinking") or {}
    if thinking.get("enabled") and "reasoning_effort" not in body:
        body["reasoning_effort"] = thinking.get("effort", "medium")
    manager.touch(filename)
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    try:
        if stream:
            r = requests.post(url, json=body, stream=True, timeout=600)
            return Response(stream_with_context(r.iter_content(chunk_size=8192)),
                            status=r.status_code, content_type="text/event-stream")
        r = requests.post(url, json=body, timeout=600)
        try:
            usage = r.json().get("usage", {})
            manager.touch(filename, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        except Exception:
            pass
        return Response(r.content, status=r.status_code, content_type="application/json")
    except Exception as e:
        return jsonify({"error": f"llama-server proxy failed: {e}"}), 502


@app.route("/v1/chat/completions", methods=["POST"])
def v1_chat():
    body = request.get_json(force=True, silent=True) or {}
    with request_sem:
        return _proxy_chat(body, stream=bool(body.get("stream")))


@app.route("/v1/completions", methods=["POST"])
def v1_completions():
    body = request.get_json(force=True, silent=True) or {}
    filename, entry = _resolve_model(body)
    if filename is None:
        return entry
    try:
        r = requests.post(f"http://127.0.0.1:{entry.port}/v1/completions", json=body, timeout=600)
        return Response(r.content, status=r.status_code, content_type="application/json")
    except Exception as e:
        return jsonify({"error": f"llama-server proxy failed: {e}"}), 502


# -- status / models -----------------------------------------------------
@app.route("/api/status")
def api_status():
    st = manager.status()
    st["backends"] = backend_mod.list_backends(paths)
    st["backend"] = config.get("backend")
    st["paths"] = paths.as_dict()
    st["version"] = __version__
    return jsonify(st)


@app.route("/api/models")
def api_models():
    return jsonify({"models": _local_models(),
                    "max_loaded_models": config.get("max_loaded_models")})


@app.route("/api/models/load", methods=["POST"])
def api_load():
    body = request.get_json(force=True, silent=True) or {}
    return jsonify(manager.load(body.get("filename", "")))


@app.route("/api/models/unload", methods=["POST"])
def api_unload():
    body = request.get_json(force=True, silent=True) or {}
    return jsonify(manager.unload(body.get("filename", "")))


@app.route("/api/models/<filename>", methods=["DELETE"])
def api_delete_model(filename):
    manager.unload(filename)
    p = paths.models_dir / Path(filename).name
    size = p.stat().st_size if p.exists() else 0
    if p.exists():
        p.unlink()
    models_store.remove(Path(filename).name)
    return jsonify({"deleted": filename, "freed_bytes": size})


@app.route("/api/models/<filename>/settings", methods=["GET", "POST"])
def api_model_settings(filename):
    if request.method == "GET":
        return jsonify(models_store.get(Path(filename).name))
    patch = request.get_json(force=True, silent=True) or {}
    return jsonify(models_store.set(Path(filename).name, patch))


@app.route("/api/models/<filename>/quantize", methods=["POST"])
def api_quantize(filename):
    body = request.get_json(force=True, silent=True) or {}
    quant = body.get("quant", "Q4_K_M").upper()
    src = paths.models_dir / Path(filename).name
    if not src.exists():
        return jsonify({"error": "model not found"}), 404
    backend = config.get("backend") or "cpu"
    tool = paths.llama_dir / backend / "llama-quantize"
    if not tool.exists():
        return jsonify({"error": f"llama-quantize not installed for backend {backend} — install that backend first"}), 503
    out_name = f"{src.stem}-{quant}.gguf"
    job_id = f"quantize:{out_name}"
    def _run():
        jobs[job_id] = {"status": "running", "quant": quant, "output": out_name}
        try:
            r = subprocess.run([str(tool), str(src), str(paths.models_dir / out_name), quant],
                               capture_output=True, text=True, timeout=3600)
            jobs[job_id] = {"status": "done" if r.returncode == 0 else "error",
                            "quant": quant, "output": out_name,
                            "log": (r.stdout or "")[-2000:] + (r.stderr or "")[-2000:]}
            if r.returncode == 0:
                models_store.set(out_name, models_store.get(src.name))
        except Exception as e:
            jobs[job_id] = {"status": "error", "quant": quant, "error": str(e)}
    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"job": job_id, "output": out_name, "status": "running"})


@app.route("/api/jobs/<job_id>")
def api_job(job_id):
    return jsonify(jobs.get(job_id, {"status": "unknown"}))


# -- config / keys -------------------------------------------------------
@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    if request.method == "GET":
        d = dict(config.data)
        d["api_keys"] = ["*" * 8 + k[-4:] if k else "" for k in d.get("api_keys", [])]
        d["paths"] = paths.as_dict()
        return jsonify(d)
    patch = request.get_json(force=True, silent=True) or {}
    # Path overrides need a restart to take effect; record them.
    config.update(patch)
    return jsonify({"ok": True})


@app.route("/api/keys/rotate", methods=["POST"])
def api_rotate():
    key = config.rotate_key()
    return jsonify({"api_key": key, "note": "Save this now — it is shown only once."})


# -- backends ------------------------------------------------------------
@app.route("/api/backends")
def api_backends():
    return jsonify({"backends": backend_mod.list_backends(paths),
                    "active": config.get("backend")})


@app.route("/api/backends/<backend>/install", methods=["POST"])
def api_backend_install(backend):
    job_id = f"backend:{backend}"
    def _run():
        jobs[job_id] = {"status": "running"}
        try:
            res = backend_mod.install_backend(
                paths, backend,
                progress_cb=lambda d, t: jobs.update({job_id: {"status": "downloading", "done": d, "total": t}}))
            jobs[job_id] = {"status": "done", **res}
        except Exception as e:
            jobs[job_id] = {"status": "error", "error": str(e)}
    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"job": job_id, "status": "running"})


@app.route("/api/backends/<backend>", methods=["DELETE"])
def api_backend_remove(backend):
    if (config.get("backend") or "cpu") == backend:
        return jsonify({"error": "cannot remove the active backend — switch backends first"}), 400
    return jsonify(backend_mod.remove_backend(paths, backend))


@app.route("/api/backends/switch", methods=["POST"])
def api_backend_switch():
    body = request.get_json(force=True, silent=True) or {}
    backend = body.get("backend", "")
    if backend not in backend_mod.BACKENDS:
        return jsonify({"error": "unknown backend"}), 400
    if not backend_mod.is_installed(paths, backend):
        return jsonify({"error": f"backend {backend} not installed — install it first"}), 400
    loaded = list(manager.loaded)
    for f in loaded:
        manager.unload(f)
    config.set("backend", backend)
    for f in loaded:
        manager.load(f)
    return jsonify({"backend": backend, "reloaded": loaded})


# -- Hugging Face --------------------------------------------------------
@app.route("/api/hf/search")
def api_hf_search():
    q = request.args.get("q", "")
    return jsonify({"results": hf_mod.search_models(q)})


@app.route("/api/hf/files")
def api_hf_files():
    repo = request.args.get("repo", "")
    return jsonify({"files": hf_mod.list_gguf_files(repo, config.get("hf_token") or "")})


@app.route("/api/hf/download", methods=["POST"])
def api_hf_download():
    body = request.get_json(force=True, silent=True) or {}
    repo, filename = body.get("repo", ""), body.get("file", "")
    job = hf_mod.DownloadJob(paths, repo, filename, config.get("hf_token") or "").start()
    hf_jobs[filename] = job
    return jsonify({"job": filename, "status": "starting"})


@app.route("/api/hf/downloads")
def api_hf_downloads():
    return jsonify({k: v.progress for k, v in hf_jobs.items()})


@app.route("/api/updates/check")
def api_updates():
    return jsonify(updater_mod.check_llama_update(paths))


def main():
    web_port = int(os.environ.get("WEB_PORT") or config.get("web_port") or 5000)
    api_port = int(os.environ.get("API_PORT") or config.get("api_port") or 1234)
    # Bind 0.0.0.0 by default: in Docker, 127.0.0.1 only listens on the
    # container's loopback, so the published ports never answer even though
    # `docker ps` shows them mapped. API keys still gate /v1/* and /api/*.
    # Set HOST=127.0.0.1 for a localhost-only bare-metal run.
    host = os.environ.get("HOST", "0.0.0.0")
    # First-run key: print it so the user can paste it into the UI.
    keys = config.get("api_keys") or []
    print(f"[llama-studio] v{__version__} web=http://{host}:{web_port} api=http://{host}:{api_port}/v1", flush=True)
    if keys:
        print(f"[llama-studio] API key (first 8 chars): {keys[0][:8]}… — full key in Settings > Rotate if lost", flush=True)
    print(f"[llama-studio] data={paths.data_dir} models={paths.models_dir}", flush=True)
    # Serve the same Flask app on both ports via two threads.
    from werkzeug.serving import make_server
    web_srv = make_server(host, web_port, app, threaded=True)
    api_srv = make_server(host, api_port, app, threaded=True)
    t = threading.Thread(target=api_srv.serve_forever, daemon=True)
    t.start()
    print(f"[llama-studio] OpenAI API on :{api_port} (same app as web UI)", flush=True)
    try:
        web_srv.serve_forever()
    finally:
        manager.stop_all()


if __name__ == "__main__":
    main()
