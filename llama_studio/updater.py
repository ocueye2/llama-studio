"""Update checks: llama.cpp releases + installed backend versions."""
from __future__ import annotations

from . import backends


def check_llama_update(paths, session=None) -> dict:
    """Compare installed backend versions against the latest release."""
    try:
        release = backends.latest_release(session)
    except Exception as e:
        return {"ok": False, "error": str(e)}
    latest = release.get("tag_name")
    out = {"ok": True, "latest": latest, "backends": []}
    for b in backends.list_backends(paths):
        if b["installed"]:
            out["backends"].append({
                "name": b["name"], "installed": b["version"],
                "update_available": bool(latest and b["version"] != latest),
            })
    return out
