"""Hugging Face GGUF discovery + download (progress, resume, verify)."""
from __future__ import annotations

import os
import threading
from pathlib import Path

import requests

HF_API = "https://huggingface.co/api"


def search_models(query: str, limit: int = 20) -> list[dict]:
    r = requests.get(f"{HF_API}/models", params={
        "search": query, "limit": limit, "filter": "gguf",
    }, timeout=30)
    r.raise_for_status()
    out = []
    for m in r.json():
        out.append({"id": m.get("id"), "downloads": m.get("downloads"),
                    "likes": m.get("likes")})
    return out


def list_gguf_files(repo_id: str, token: str = "") -> list[dict]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    r = requests.get(f"{HF_API}/models/{repo_id}/tree/main", headers=headers, timeout=30)
    r.raise_for_status()
    out = []
    for f in r.json():
        if f.get("type") == "file" and f.get("path", "").lower().endswith(".gguf"):
            out.append({"path": f["path"], "size": f.get("size"),
                        "url": f"https://huggingface.co/{repo_id}/resolve/main/{f['path']}"})
    return out


class DownloadJob:
    def __init__(self, paths, repo_id: str, filename: str, token: str = ""):
        self.paths = paths
        self.repo_id = repo_id
        self.filename = filename
        self.token = token
        self.progress = {"done": 0, "total": 0, "status": "starting", "error": ""}
        self._thread: threading.Thread | None = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        dest = self.paths.models_dir / Path(self.filename).name
        tmp = self.paths.downloads_dir / (Path(self.filename).name + ".part")
        self.paths.downloads_dir.mkdir(parents=True, exist_ok=True)
        self.paths.models_dir.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{self.repo_id}/resolve/main/{self.filename}"
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            done = tmp.stat().st_size if tmp.exists() else 0
            if done:
                headers["Range"] = f"bytes={done}-"
            r = requests.get(url, headers=headers, stream=True, timeout=60)
            r.raise_for_status()
            total = int(r.headers.get("content-length") or 0) + done
            self.progress["total"] = total
            self.progress["done"] = done
            self.progress["status"] = "downloading"
            mode = "ab" if done and r.status_code == 206 else "wb"
            if mode == "wb":
                done = 0
                self.progress["done"] = 0
            with open(tmp, mode) as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    done += len(chunk)
                    self.progress["done"] = done
            if total and done < total:
                self.progress["status"] = "error"
                self.progress["error"] = "incomplete download"
                return
            os.replace(tmp, dest)
            self.progress["status"] = "done"
        except Exception as e:
            self.progress["status"] = "error"
            self.progress["error"] = str(e)
