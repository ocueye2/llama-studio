# LlamaStudio

LM Studio-style local AI, open, on **llama.cpp** — with auto-updates.

Web UI + OpenAI-compatible API (`http://localhost:1234/v1`), per-model settings,
Hugging Face GGUF downloads, live token/context stats, and CPU / CUDA / Vulkan
backends you install, switch, and remove from the UI.

## Pull from GitHub

Clone the repo (or update an existing checkout):

```bash
git clone https://github.com/ocueye2/llama-studio.git
cd llama-studio
# later, to update:
git pull
```

Or pull just the prebuilt Docker image (no clone needed for the image itself,
but you still need `docker-compose.yml` from the repo — grab it with the clone
above, or download it raw):

```bash
docker pull ghcr.io/ocueye2/llama-studio:latest
docker compose pull   # re-pulls the image named in docker-compose.yml
docker compose up -d  # restarts on the new image; data/ is a volume, so models + settings survive
```

## Quickstart

```bash
docker compose up -d
# Web UI: http://localhost:5000 — paste the API key printed on first start
# OpenAI API: http://localhost:1234/v1
```

Bare metal (after cloning above):
```bash
pip install -r requirements.txt
python app.py
```

## Storage — one `data/` folder

Everything lives under `data/` by default (one volume, one backup):

```
data/
  models/            # GGUFs (+ mmproj + draft models)
  settings/
    models.json      # per-model settings
    config.json      # global settings + API keys
  chats.db
  llama-server/cpu| cuda| vulkan/
  downloads/
```

Split it if you want: `DATA_DIR`, `MODELS_DIR`, `SETTINGS_DIR` env vars
(or Settings in the UI) override each sub-path.

## Features (v1)

- **Chat UI** with streaming, image upload (vision models), collapsible
  Thinking blocks, and tool-call cards.
- **Per-model settings**: context window, GPU layers, temp/top-p/top-k,
  system prompt, chat template, thinking (toggle + effort), tool calling,
  vision/mmproj, flash-attn, KV-cache quantization (`f16`/`q8_0`/`q4_0`).
- **Speculative decoding**: draft model + draft-max/min/p-min per model.
- **Quantization**: quantize any local GGUF in the UI (`Q4_K_M`, `Q5_K_M`,
  `Q8_0`, …) via `llama-quantize`; HF downloads list quants to pick from.
- **Multi-model**: several models loaded at once, `max_loaded_models`
  limit (default 3) — over-limit loads queue FIFO instead of failing.
  Idle models auto-unload.
- **Live status**: loaded models, prompt/generated tokens, context used,
  tokens/sec, KV cache, VRAM/RAM, queue — polling every 2s.
- **Backends**: CPU / CUDA / Vulkan — install, switch, test, and remove
  from Settings. The app downloads the matching llama.cpp build.
- **Auto-updates**: llama.cpp releases checked on startup/daily, with
  rollback to the previous binary.
- **OpenAI API**: `/v1/models`, `/v1/chat/completions` (streaming,
  `tools`, `reasoning_effort`, `image_url`), `/v1/completions`.
  API keys on from day one — first run generates one, rotate in Settings.
- **Models**: load/unload/delete from the UI, HF search + GGUF download
  with progress/resume.

## Tests

```bash
pip install pytest && python -m pytest tests/ -q
```

Sandbox-verified only (no GPU, no real multi-GB model load). Real GPU
offload, real llama.cpp loads, and large HF downloads need a run on
your own machine.
