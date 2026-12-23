import json

import pytest
from fastapi.testclient import TestClient

from proportions import web
from proportions.server import app


@pytest.fixture
def small_assets(tmp_path, monkeypatch):
    """Stand-ins for the model and runtime files, which are large downloads."""
    models = {}
    for i, name in enumerate(web.MODEL_URLS):
        path = tmp_path / f"{name}-source.onnx"
        path.write_bytes(b"m" * (10 + i))
        models[name] = path
    runtime = {}
    for name in web.ORT_FILES:
        path = tmp_path / name
        path.write_bytes(b"runtime")
        runtime[name] = path
    monkeypatch.setattr(web, "model_files", lambda: models)
    monkeypatch.setattr(web, "vendor_files", lambda: runtime)
    return models


def test_server_hands_out_the_site_with_isolation_headers(small_assets):
    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200 and 'src="app.js"' in page.text
        assert page.headers["cross-origin-opener-policy"] == "same-origin"
        assert page.headers["cross-origin-embedder-policy"] == "require-corp"
        assert client.get("/engine/worker.js").status_code == 200
        assert client.get("/data/spec.json").json() == json.loads(json.dumps(web.web_spec()))
        assert client.get("/data/reference.json").json()["calibration"]["ratio_ids"]

        manifest = client.get("/models/manifest.json").json()
        assert {m["file"] for m in manifest["models"].values()} == {"det.onnx", "wholebody.onnx", "body.onnx"}
        body = client.get("/models/wholebody.onnx")
        assert len(body.content) == manifest["models"]["wholebody"]["bytes"]
        assert client.get("/models/other.onnx").status_code == 404
        assert client.get("/vendor/ort/ort.all.min.mjs").content == b"runtime"


def test_manifest_version_changes_with_the_models(small_assets):
    before = web.models_manifest(small_assets)["version"]
    small_assets["det"].write_bytes(b"a different model")
    assert web.models_manifest(small_assets)["version"] != before


def test_export_writes_a_self_contained_site(small_assets, tmp_path):
    out = web.export_site(tmp_path / "site")
    for path in ("index.html", "app.js", "engine/worker.js", "data/reference.json", "vendor/ort/ort.all.min.mjs"):
        assert (out / path).is_file(), path
    assert json.loads((out / "data" / "spec.json").read_text())["ratios"]
    manifest = json.loads((out / "models" / "manifest.json").read_text())
    for entry in manifest["models"].values():
        assert (out / "models" / entry["file"]).stat().st_size == entry["bytes"]
    # The page must not point at server-only routes or absolute paths.
    sources = (out / "index.html").read_text() + (out / "app.js").read_text()
    assert "/api/" not in sources and 'href="/' not in sources and 'src="/' not in sources
