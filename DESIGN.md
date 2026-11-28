# LlamaStudio — Design Doc (v0.2, 2026-11-28)

**Confirmed 2026-11-28:** name `llama-studio` approved. Backends: CPU + CUDA + Vulkan, all three. Multi-model: several loaded at once, with a user-set limit — over-limit requests queue instead of failing. API port stays 1234. API keys on from day one.
Repo: `ocueye2/llama-studio` (public, per proposal).
Tagline: LM Studio-style local AI, open, on llama.cpp, with auto-updates.

## 1. Goal
A self-hosted replacement for LM Studio that the user runs himself:
- Web UI to chat, manage models, and control every LM Studio-like setting.
- OpenAI-compatible API so existing tools (Jarvis, LM Studio clients, OpenAI SDKs) work unchanged.
- llama.cpp as the only inference backend — no Ollama, no vLLM, no closed runtime.
- Dependencies update themselves (llama.cpp binary + Python deps), with rollback.
- Models + settings live together under one `data/` folder that is a Docker volume, so a rebuild never loses them — with each sub-path overridable for a split setup (see §3).
- First-class support for **tools, images, and thinking** (added 2026-11-28) — tool calling, vision/image input, and reasoning/thinking output are v1 requirements, not later add-ons (see §4, §7, §8).
- **Speculative decoding + quantization** (added 2026-11-28) — per-model speculative decoding with a draft model, KV-cache quantization, and in-app GGUF quantization to a chosen quant (see §4a).

Non-goals for v1: multi-user accounts, cloud sync, image generation, RAG / embeddings server (embeddings endpoint only if the loaded model supports it), fine-tuning, Safetensors / non-GGUF inference.

## 2. Architecture (proposed: Flask, per user pattern)

```
Browser / API client
  |
  |  HTTP :5000 (Web UI) + :1234 (OpenAI API, same Flask app, or proxied)
  v
Flask app (app.py, stdlib + Flask + requests only, no heavy framework)
  |-- Web UI: chat, models, settings, downloads, logs, updates
  |-- OpenAI API: /v1/models, /v1/chat/completions, /v1/completions
  |-- ModelManager: start/stop/restart llama-server subprocess
  |-- SettingsStore: data/settings/models.json + data/settings/config.json (paths overridable, see §3)
  |-- HFDownloader: huggingface_hub API (no token needed for public GGUF)
  |-- Updater: checks ggml-org/llama.cpp releases + pip deps
  v
llama-server (official prebuilt binary, downloaded/updated by the app)
  --model data/models/<file>.gguf --port 8080 (internal, localhost only)
  --ctx-size, --n-gpu-layers, --temp, --top-p, etc. from per-model settings
  --mmproj data/models/<mmproj>.gguf when the model is a vision model (images)
  --jinja / tool + reasoning flags from per-model settings (tools, thinking)
```

Why llama-server binary, not llama-cpp-python:
- It is the canonical llama.cpp server, gets new features (tool calling, thinking, multimodal) first.
- One binary per backend (CPU / CUDA / Vulkan — see §2a) — the app downloads the right asset from the GitHub release.
- Flask just manages it as a subprocess and proxies the OpenAI calls to it (llama-server is already OpenAI-compatible for chat/completions, so Flask adds auth, model switching, and the UI on top).

## 2a. Backends: CPU / CUDA / Vulkan — choose in the Web UI (added 2026-11-28)

- Backends are selectable in the Web UI (Settings → Backend/Runtime), not a build-time-only choice: **CPU, CUDA, Vulkan**. Metal is out of scope for v1 (no macOS host in the plan).
- Each backend is a separate llama.cpp build, installed side by side under `data/llama-server/<backend>/` (e.g. `cpu/`, `cuda/`, `vulkan/`), each with its own `version.txt`. Switching backends stops the running server and restarts it with the chosen backend's binary + the loaded model's saved settings.
- **Auto-install from the UI**: picking a backend that isn't installed yet downloads its prebuilt llama-server asset from the llama.cpp GitHub release (with progress, size, and version shown), verifies it, and marks it installed. No terminal / manual download needed. The app also checks prerequisites and reports them plainly: CUDA needs a working NVIDIA driver (`nvidia-smi` present); Vulkan needs a Vulkan loader/driver; CPU needs nothing extra. If a prerequisite is missing, the UI says so instead of failing on load.
- **Remove from the UI**: each installed backend has a Remove button — stops it first if it's the active one (or blocks removal while active, with a switch-first prompt), deletes its folder under `data/llama-server/<backend>/`, and shows the space freed. The last backend can't be removed while a model needs it.
- **Configure in the UI**: backend choice, per-backend auto-update on/off, `n_gpu_layers` default per backend (CPU = 0, CUDA/Vulkan = offload all), and a "Test backend" button that starts llama-server with a tiny prompt and reports tokens/sec. Docker: the image ships CPU by default; CUDA is a separate image tag / build arg that includes the CUDA runtime, and Vulkan needs `--device /dev/dri` passed through in compose (documented, opt-in).

Why Flask: matches all the user's other self-hosted tools (Jarvis, StudyMCP, ha-ar-control, Super Sudo). He can run it bare-metal with `python app.py` or in Docker.

## 3. Storage — one `data/` folder, with split-path overrides (added 2026-11-28)

Lazy default: **everything lives under one folder called `data/`** — models together with settings, so one volume / one backup covers it all.

```
./data/                     <- DATA_DIR, default ./data, single Docker volume
  models/                   <- GGUF files
  settings/
    models.json             <- per-model settings registry (one entry per GGUF)
    config.json             <- global settings: ports, idle timeout, update channel, API key
  chats.db                  <- chat history (local only, v1: SQLite)
  llama-server/             <- downloaded llama.cpp binaries + version.txt
  downloads/                <- partial HF downloads (resume support)
```

Specific / split setup: every sub-path is overridable, so a user who wants models on a big drive and settings elsewhere can do that without forking:
- Env vars (also settable in Settings UI, stored in `data/settings/config.json`): `DATA_DIR` (default `./data`), `MODELS_DIR` (default `$DATA_DIR/models`), `SETTINGS_DIR` (default `$DATA_DIR/settings`), `CHATS_DB` / `DOWNLOADS_DIR` / `LLAMA_DIR` (defaults under `$DATA_DIR`).
- The app resolves paths at startup: if an override is set, it uses that; otherwise it falls back under `data/`. The UI shows the resolved path for each (models, settings, chats, downloads) so there's no guessing where things are.
- Moving a folder is just moving files + changing one path — the registry stores model filenames relative to `MODELS_DIR`, not absolute paths.

docker-compose.yml — lazy (one volume):
```yaml
volumes:
  - ./data:/app/data
```

docker-compose.yml — split (example: models on a big disk):
```yaml
volumes:
  - ./data:/app/data
  - /mnt/big/models:/app/data/models   # overrides MODELS_DIR location
environment:
  - MODELS_DIR=/app/data/models
```

Never store a model or its settings inside the image. A `docker compose pull && up` keeps everything.

## 4. Per-model settings (saved per model, applied on load)

Stored in `data/settings/models.json` (default; see §3 for overrides), keyed by GGUF filename. UI edits them, load uses them.

Inference / llama-server:
- `n_ctx` (context window, default 8192, LM Studio-style presets 4096 / 8192 / 32768 / 131072)
- `n_gpu_layers` (0 = CPU, -1 / 999 = offload all; auto-detect default)
- `n_batch`, `n_ubatch`, `n_threads`, `n_threads_batch`
- `flash_attn` (on/off), `cache_type_k/v`, `rope_scaling` / `rope_freq_base`
- `embedding` (on/off — only for embedding models)

Sampling (defaults, overridable per chat turn):
- `temperature`, `top_p`, `top_k`, `min_p`, `typical_p`
- `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`
- `seed` (-1 = random), `max_tokens`, `stop` (list)

Behaviour:
- `system_prompt` (per model)
- `chat_template` (auto from model, or override: ChatML / Llama-3 / Gemma / Qwen / custom Jinja)
- `thinking` — `enabled` (bool), `effort` (low/medium/high, mapped to reasoning tokens / `reasoning_effort` where the model supports it), `show_thinking` in UI, `thinking_budget` (max reasoning tokens, optional). llama-server returns reasoning in `reasoning_content` / `<think>` blocks — Flask passes it through and the UI shows it in a collapsible Thinking block, separate from the final answer. Toggle per model and per chat; off = model answers directly.
- `tool_calling` — `enabled` (bool), `mode` (native llama.cpp tools / strict), `allowed_tools` note; exposed via OpenAI `tools` param, passed through to llama-server. Tool calls come back as OpenAI `tool_calls`, shown in the UI as a tool-call card (name + args), with tool results fed back into the next turn. Requires a model with a tool-capable chat template; if the model/template can't do tools, the UI warns instead of silently failing.
- `images / vision` — `vision_enabled` (bool, auto-detected from model + mmproj), `mmproj_file` (the matching vision projector GGUF, stored in `data/models/`, picked in the UI or auto-matched by name, e.g. `qwen3-vl-8b-mmproj.gguf`). When set, llama-server starts with `--mmproj`. Chat accepts image uploads (paste / drag-drop / file picker) and OpenAI `image_url` content parts (`data:` URLs + `http(s):` URLs); images are sent to llama-server, shown as thumbnails in the chat, and stored with the chat (under `data/`, not in the model folder). Non-vision models reject images with a clear message.
- `jinja_template_file` optional

Global (not per model): `backend` (cpu / cuda / vulkan, default cpu, changeable in UI — see §2a; all three backends installable), `max_loaded_models` (default 3), `max_concurrent_requests` (default 4), `idle_unload_minutes` (default 30, 0 = never), `preload_last_model` (bool), `api_port` (default 1234, kept — confirmed), `web_port` (default 5000), `api_keys` (list, auto-generated on first run — see §8).

## 4a. Speculative decoding + quantization (added 2026-11-28)

- **Speculative decoding** (per model): `speculative.enabled` (bool, default off), `speculative.draft_model` (a small GGUF in `data/models/`, e.g. a 0.5B–1B draft for a 7B–8B target), `speculative.draft_max` (default 16), `speculative.draft_min` (default 5), `speculative.draft_p_min` (default 0.9). Passed to llama-server as `--draft-model <file> --draft-max <n> --draft-min <n> --draft-p-min <x>`. UI shows the draft model picker, and live status shows draft acceptance rate when llama-server reports it. Requires a draft model from the same family/tokenizer as the target; UI warns on mismatch (same base name check, best-effort).
- **KV-cache quantization** (per model): `cache_type_k` / `cache_type_v` (default `f16`, options `f16` / `q8_0` / `q4_0`), passed as `--cache-type-k/v`. Saves VRAM/RAM at large contexts, at a small quality cost — shown in the settings UI with that note.
- **GGUF quantization in the app**: Models tab → Quantize — pick a local GGUF + target quant (`Q4_K_M` (default, recommended), `Q5_K_M`, `Q8_0`, `Q4_0`, `Q2_K`, `IQ4_XS`, `F16`), runs `llama-quantize` from the active backend's install (`data/llama-server/<backend>/llama-quantize`, downloaded with the backend), with progress in the UI, output as `<name>-<quant>.gguf` in `data/models/`, auto-registered with copied per-model settings. Original is never overwritten. If `llama-quantize` isn't in the backend install, the UI offers to (re)install that backend.
- **Download-time quant choice**: HF download already lists quants per file — the recommended `Q4_K_M` is highlighted, and the quant is shown in the Models list (parsed from the filename).

## 5. Auto load / unload — multi-model + queue (confirmed 2026-11-28)

- **Several models loaded at once in v1** (one llama-server process per loaded model, internal ports 8080, 8081, …). Loading a second model does not unload the first.
- **Limit + queue:** `max_loaded_models` (global setting, default 3, user-settable in Settings) caps how many can be loaded at once. If a load is requested while at the limit, it does **not** fail or evict — it goes into a FIFO load queue (`queued` state in UI + `GET /api/status`). When a slot frees (manual unload or idle unload), the next queued model loads automatically. Chat/API requests for a queued or loading model wait in the same queue and return once the model is up (with a "queued / loading model…" state, not an error).
- `max_concurrent_requests` (default 4, user-settable) caps in-flight chat completions; over-limit requests also queue FIFO instead of 429ing.
- Auto-load on startup: last-used models (up to the limit), if `preload_last_model` is on.
- Auto-unload: per-model idle timer — if no chat/API request for that model for `idle_unload_minutes`, stop its server to free VRAM/RAM. Next request reloads it automatically (via the queue if at the limit).
- Status endpoint: `GET /api/status` — loaded models, queued models, uptime, VRAM/RAM, ctx used, llama.cpp version, queue depth.
- Eviction is manual only in v1 — no silent LRU eviction. The user unloads from the UI/API to free a slot.

## 6. Hugging Face download in the Web UI

- Search box: query `huggingface_hub` API (`HfApi.list_models`, filter `gguf`), or paste a full `user/repo` or HF URL.
- Model page: lists GGUF files in the repo with size + quant (Q4_K_M, Q5_K_M, Q8_0, etc.), recommended quant highlighted (Q4_K_M default).
- Download: streaming download with progress bar (bytes / %, speed, ETA), pause/cancel, resume on restart (HTTP Range), SHA/size check at end, then auto-register in `models.json` with defaults.
- Optional HF token in Settings (for gated models) — stored in `data/settings/config.json`, never logged, never sent to the browser.
- GGUF only in v1. Safetensors download is listed as a future option, not inference.

## 7. Web UI

Single-page app, no build step (vanilla JS + Flask templates, like Jarvis/StudyMCP):
- **Chat**: model picker (loads that model), message list, streaming tokens, collapsible Thinking block, tool-call cards (name + args + result), image upload (paste / drag-drop / picker, thumbnails in the message, vision badge when the loaded model supports images), system-prompt edit per chat, temp/context shown, stop/regenerate, save/export chat.
- **Models**: local GGUF list (size, quant, loaded badge), Load/Unload/Delete, per-model Settings drawer (all fields in §4), "Download from Hugging Face" tab. Delete: stops the model if loaded, deletes the GGUF file + its entry in `models.json`, confirms first, shows space freed.
- **Live status (added 2026-11-28)**: dashboard that updates live (SSE/poll every ~2s, no refresh) — loaded model(s), tokens in current context (prompt tokens / generated tokens / total), context used vs `n_ctx` (bar + %), tokens/sec, time-to-first-token, KV cache used, VRAM/RAM used, GPU layers, uptime, request count, llama.cpp version. Data from llama-server `/health`, `/slots`, and `/metrics` (Prometheus), proxied via Flask `GET /api/status` + `GET /api/metrics`.
- **Settings**: global settings (§4), Backend picker (CPU / CUDA / Vulkan — Install / Remove / Test, version + size per backend, see §2a), llama.cpp version + Update button, API key, ports, idle timeout, HF token.
- **Logs**: llama-server stdout/stderr tail, download log, update log.

Design: LM Studio-like dark UI, but this app's own look — not a pixel clone.

## 8. OpenAI-compatible endpoint

Flask exposes on `api_port` (default 1234, to be a drop-in for LM Studio at `http://localhost:1234/v1`):
- `GET /v1/models` — local models, with `loaded` flag
- `POST /v1/chat/completions` — streaming (SSE) + non-streaming, `tools` / `tool_choice` passthrough, `temperature/top_p/max_tokens` overrides per request, `reasoning_effort` passthrough, `reasoning_content` returned when the model thinks, and `image_url` content parts (`{"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}`) for vision models
- `POST /v1/completions` — plain completions
- `GET /v1/models/{id}` , `GET /health`, `POST /api/load` (extension: load a model by id), `POST /api/unload`
- Auth (confirmed 2026-11-28 — API keys on from day one): `api_keys` list in `data/settings/config.json`. First run auto-generates a key and shows it once in the UI + logs (rotate/regenerate in Settings, add extra keys, revoke). `Authorization: Bearer <key>` required for `/v1/*` and `/api/*` (except `/health`). Web UI uses a session cookie after first setup; localhost-only bind by default (127.0.0.1, `0.0.0.0` opt-in in Docker).

Implementation: Flask proxies chat/completions to the running llama-server's own OpenAI endpoint (`127.0.0.1:8080/v1/...`), injecting the per-model defaults when the client doesn't override them. That keeps llama.cpp as the source of truth for sampling/tool format.

## 9. Auto-updates to dependencies

- **llama.cpp**: on startup + daily + manual button, check `api.github.com/repos/ggml-org/llama.cpp/releases/latest`. If newer than `data/llama-server/<backend>/version.txt`, download the matching prebuilt asset for each *installed* backend (CPU/CUDA/Vulkan), verify size, keep the old binary as `llama-server.prev`, swap, restart the loaded model. Rollback button restores `.prev`. Uninstalled backends are not updated — install them first from the UI (§2a).
- **Python deps**: `pip install -r requirements.txt --upgrade` check on startup (opt-in toggle `auto_update_deps`, default on for Docker, off for bare-metal? — to confirm). Pinned versions in `requirements.txt`, with a `requirements.lock` generated after a successful update.
- **App itself**: "Check for updates" in UI shows latest GitHub release/tag of this repo; update is a `git pull` / re-pull of the Docker image, not silent self-overwrite.
- All update actions are logged and shown in the UI; a failed update never kills the running model.

## 10. Docker + GitHub Action (as requested)

- `Dockerfile`: python:3.12-slim base, installs Flask + requests + huggingface_hub, downloads llama-server at build time for the target arch (CPU default; CUDA variant via build arg), `VOLUME ["/app/data"]`, `EXPOSE 5000 1234`. **Trap fixed 2026-11-28:** `COPY app.py llama_studio/ templates/ static/ ./` flattens directories, so `llama_studio/*.py` landed loose in `/app` and the app died with `No module named 'llama_studio'` (exit 1, Restarting loop, no ports). Use one COPY per directory. Also bind `0.0.0.0` in Docker — `127.0.0.1` only listens on the container loopback, so published ports never answer.
- `docker-compose.yml`: the volume mapping in §3, `restart: unless-stopped`, `device_requests` for GPU optional (commented, enable for CUDA).
- `.github/workflows/docker.yml`: on push to `main` + tags, build + push to `ghcr.io/ocueye2/llama-studio` (CPU + CUDA tags), with build cache.
- `.github/workflows/ci.yml`: on PR/push, run `python -m py_compile`, unit tests (settings store, HF file parsing, model-manager mock, OpenAI proxy mock), no GPU needed in CI.
- README: quickstart (Docker + bare-metal), ports, volume layout, API examples, screenshots placeholder.

## 11. Tests (v1, sandbox-verifiable, no GPU)

- Settings store: save/load per-model settings, defaults fill, unknown fields ignored.
- Model manager: start/stop with a fake `llama-server` script, switch model kills old process, idle-unload timer fires.
- HF parser: GGUF file list from a canned HF API response, quant picking.
- OpenAI proxy: mocked llama-server, streaming passthrough, tool-call passthrough.
- Updater: version compare, rollback restores `.prev`.
- Live status: mocked `/slots` + `/metrics` parsed into tokens/context/VRAM, updates without reload.
- Delete model: loaded model stopped first, file + registry entry removed, missing file handled cleanly.
- Tools / images / thinking: mocked llama-server returns a `tool_calls` round-trip, an `image_url` part is accepted for a vision model and rejected for a non-vision one, and a thinking response returns `reasoning_content` separate from `content`.
- Backends: install/remove/switch is tested with fake backend folders — switching picks the right binary path, removing the active backend is blocked until switched, and a missing CUDA driver is reported as a prerequisite error, not a crash.

NOT verifiable in sandbox: real GPU offload, real llama.cpp load of a multi-GB GGUF, real HF download of a large file, Docker build (sandbox can't run containers). Those need a run on the user's machine / Dokploy.

## 12. Decisions (confirmed 2026-11-28) + remaining open questions

Confirmed:
- Name `llama-studio`, repo `ocueye2/llama-studio`.
- Backends: CPU + CUDA + Vulkan, all installable from the UI.
- Multi-model: several loaded at once, `max_loaded_models` limit (default 3), over-limit loads/requests queue FIFO.
- API port stays 1234. API keys on from day one.
- Backend: Flask (no objection — his standard).

Still open (defaults in the doc unless he says otherwise):
1. HF: GGUF only, or also allow Safetensors download (storage only)?
2. Chat history: keep chats in the app (SQLite) — assumed yes, LM Studio-style.
3. Thinking: toggle + effort (low/medium/high) — assumed yes.
4. Tool calling: chat + tools passthrough via llama-server — assumed yes for v1.
5. Docker: CPU image first, CUDA tag too — assumed yes.
