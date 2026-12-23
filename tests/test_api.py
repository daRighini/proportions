import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from proportions.server import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def png(color=(120, 140, 160), size=(320, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def test_meta_describes_ratios_and_profiles(client):
    meta = client.get("/api/meta").json()
    assert {r["id"] for r in meta["ratios"]} >= {"heads_tall", "arm_to_stature", "leg_to_stature"}
    assert meta["profiles"][0]["id"] == meta["default_profile"] == "adult"
    assert any(p["id"] == "age_4_5" for p in meta["profiles"])


def test_unreadable_upload_is_rejected(client):
    res = client.post("/api/analyze", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert res.status_code == 400 and "could not be read" in res.json()["detail"]


def test_image_without_a_person_reports_none(client):
    try:
        from proportions.pose import get_estimator

        get_estimator()
    except Exception as exc:  # models need a first-time download
        pytest.skip(f"pose models unavailable: {exc}")
    res = client.post("/api/analyze", files={"file": ("blank.png", png(), "image/png")})
    body = res.json()
    assert res.status_code == 200 and body["person_detected"] is False and body["persons"] == []
    assert body["image"] == {"width": 320, "height": 240}


def test_compare_scores_only_ratios_measured_in_every_image(client):
    full = [dict(id="heads_tall", value=7.3), dict(id="shoulder_to_head", value=1.4), dict(id="face_width_to_head", value=0.65),
            dict(id="hip_to_shoulder", value=0.64), dict(id="leg_to_stature", value=0.8)]  # absurd legs
    upper = [dict(id="shoulder_to_head", value=1.4), dict(id="face_width_to_head", value=0.65),
             dict(id="hip_to_shoulder", value=0.64), dict(id="torso_to_head", value=2.2)]
    body = client.post("/api/compare", json={"items": [full, upper]}).json()
    assert body["common"] == ["shoulder_to_head", "face_width_to_head", "hip_to_shoulder"]
    # The leg anomaly is outside the common set, so both rank as equally typical.
    assert body["results"][0]["adult"] == body["results"][1]["adult"]
    assert body["results"][0]["adult"]["verdict"] == "typical"
