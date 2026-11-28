"""Backend management: CPU / CUDA / Vulkan llama-server builds.

Each backend lives under ``data/llama-server/<backend>/`` with its own
``version.txt``. Install downloads the matching prebuilt asset from the
llama.cpp GitHub releases; remove deletes the folder; switch restarts
the loaded models with the new binary.
"""
from __future__ import annotations

import io
import json
import shutil
import zipfile
from pathlib import Path

import requests

BACKENDS = ("cpu", "cuda", "vulkan")
# Substrings matched against llama.cpp release asset names.
ASSET_HINTS = {
    "cpu": ["ubuntu-x64", "linux-x64"],
    "cuda": ["cuda"],
    "vulkan": ["vulkan"],
}
LLAMA_RELEASES_LATEST = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"


def backend_dir(paths, backend: str) -> Path:
    return paths.llama_dir / backend


def binary_path(paths, backend: str) -> Path:
    return backend_dir(paths, backend) / "llama-server"


def is_installed(paths, backend: str) -> bool:
    return binary_path(paths, backend).exists()


def installed_version(paths, backend: str) -> str | None:
    vf = backend_dir(paths, backend) / "version.txt"
    return vf.read_text().strip() if vf.exists() else None


def prerequisite_check(backend: str) -> dict:
    """Plain-language prerequisite check; never crashes, just reports."""
    if backend == "cuda":
        ok = shutil.which("nvidia-smi") is not None
        return {"ok": ok, "detail": "nvidia-smi found" if ok else "nvidia-smi not found — install an NVIDIA driver first"}
    if backend == "vulkan":
        # Vulkan loader presence is best-effort: check for vulkaninfo / loader lib.
        ok = shutil.which("vulkaninfo") is not None or any(
            Path(p).exists() for p in ("/usr/lib/x86_64-linux-gnu/libvulkan.so.1", "/usr/lib/libvulkan.so.1")
        )
        return {"ok": ok, "detail": "Vulkan loader found" if ok else "No Vulkan loader detected — install Vulkan drivers first (still installable, may fail on load)"}
    return {"ok": True, "detail": "CPU needs no extra driver"}


def list_backends(paths) -> list[dict]:
    out = []
    for b in BACKENDS:
        d = backend_dir(paths, b)
        size = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) if d.exists() else 0
        out.append({
            "name": b,
            "installed": is_installed(paths, b),
            "version": installed_version(paths, b),
            "size_bytes": size,
            "prerequisite": prerequisite_check(b),
        })
    return out


def latest_release(session: requests.Session | None = None) -> dict:
    s = session or requests
    r = s.get(LLAMA_RELEASES_LATEST, timeout=30, headers={"Accept": "application/vnd.github+json"})
    r.raise_for_status()
    return r.json()


def pick_asset(release: dict, backend: str) -> dict | None:
    hints = ASSET_HINTS[backend]
    assets = release.get("assets", [])
    # Prefer ubuntu builds, then any linux build with the hint.
    def score(a: dict) -> int:
        name = a.get("name", "").lower()
        if backend == "cuda" and "cuda" not in name:
            return -1
        if backend == "vulkan" and "vulkan" not in name:
            return -1
        if backend == "cpu" and ("cuda" in name or "vulkan" in name):
            return -1
        s = 0
        if "ubuntu" in name:
            s += 2
        if name.endswith(".zip"):
            s += 1
        return s
    scored = [(score(a), a) for a in assets]
    scored = [(s, a) for s, a in scored if s >= 0]
    if not scored:
        return None
    scored.sort(key=lambda t: t[0], reverse=True)
    return scored[0][1]


def install_backend(paths, backend: str, progress_cb=None, session=None) -> dict:
    """Download + extract the backend's llama-server. Returns status dict."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}")
    release = latest_release(session)
    asset = pick_asset(release, backend)
    if not asset:
        raise RuntimeError(f"no {backend} asset found in llama.cpp release {release.get('tag_name')}")
    url = asset["browser_download_url"]
    s = session or requests
    r = s.get(url, timeout=120, stream=True)
    r.raise_for_status()
    total = int(r.headers.get("content-length") or asset.get("size") or 0)
    buf = io.BytesIO()
    done = 0
    for chunk in r.iter_content(chunk_size=1 << 20):
        if not chunk:
            continue
        buf.write(chunk)
        done += len(chunk)
        if progress_cb:
            progress_cb(done, total)
    buf.seek(0)
    dest = backend_dir(paths, backend)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(buf) as zf:
        # Extract only the server binary (and anything next to it).
        names = [n for n in zf.namelist() if n.rsplit("/", 1)[-1] in ("llama-server", "llama-server.exe")]
        if not names:
            # Fall back: extract the whole archive (small, prebuilt zips).
            zf.extractall(dest)
        else:
            for n in names:
                target = dest / Path(n).name
                target.write_bytes(zf.read(n))
    binp = binary_path(paths, backend)
    if binp.exists():
        binp.chmod(0o755)
    (dest / "version.txt").write_text(release.get("tag_name", "unknown"))
    return {"backend": backend, "version": release.get("tag_name"), "installed": True}


def remove_backend(paths, backend: str) -> dict:
    d = backend_dir(paths, backend)
    size = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) if d.exists() else 0
    shutil.rmtree(d, ignore_errors=True)
    return {"backend": backend, "removed": True, "freed_bytes": size}
