import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app as appmod


def test_health_no_auth():
    c = appmod.app.test_client()
    r = c.get("/health")
    assert r.status_code == 200
    assert r.json["status"] == "ok"


def test_v1_models_requires_key():
    c = appmod.app.test_client()
    assert c.get("/v1/models").status_code == 401
    key = appmod.config.get("api_keys")[0]
    r = c.get("/v1/models", headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 200
    assert r.json["object"] == "list"


def test_status_requires_key_and_shows_backends():
    c = appmod.app.test_client()
    key = appmod.config.get("api_keys")[0]
    r = c.get("/api/status", headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 200
    assert "loaded" in r.json and "queued" in r.json
    assert len(r.json["backends"]) == 3
