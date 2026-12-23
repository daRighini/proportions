"""Everything the browser app needs besides its own source files.

The analysis runs in the visitor's browser. The site therefore consists of

* the static front end (``static/``),
* ``data/spec.json`` and ``data/reference.json``: the constants, ratio
  definitions and reference ranges, exported from this package so that the
  browser and Python implementations cannot drift apart,
* ``models/``: the three ONNX models and a manifest,
* ``vendor/ort/``: the onnxruntime-web runtime.

`export_site` writes all of it to a directory that any static web server can
host.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path

from . import analyze, measure, pose, scoring
from .ratios import RATIOS
from .reference import DATA_DIR, DEFAULT_PROFILE

STATIC_DIR = Path(__file__).parent / "static"

ORT_VERSION = "1.31.1"
ORT_BASE_URL = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/"
# File name -> SHA-256 of the published file.
ORT_FILES = {
    "ort.all.min.mjs": "d95eb420c46e4e2b72a83aa906ff9a06baa9223a7809c8ce1c905b4c1ddedfa5",
    "ort-wasm-simd-threaded.jsep.mjs": "7838b4b2e77d6f1a739cd0de800e7f18a089328b365e6af4d416a88a94fd7fd3",
    "ort-wasm-simd-threaded.jsep.wasm": "5ab8361783822d02a57d1e97cf2514bceb451a628f2b29ae0d7b6e618201ff8f",
}
# Name used by the browser -> where the model comes from.
MODEL_URLS = {"det": pose.DET_MODEL, "wholebody": pose.WHOLEBODY_MODEL, "body": pose.HALPE_MODEL}


def cache_dir() -> Path:
    return Path(os.environ.get("PROPORTIONS_CACHE") or Path.home() / ".cache" / "proportions")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def vendor_files() -> dict[str, Path]:
    """The onnxruntime-web files, downloaded once and verified by hash."""
    folder = cache_dir() / f"ort-{ORT_VERSION}"
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, expected in ORT_FILES.items():
        path = folder / name
        if not path.exists():
            tmp = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(ORT_BASE_URL + name, tmp)
            if _sha256(tmp) != expected:
                tmp.unlink()
                raise RuntimeError(f"{name} from {ORT_BASE_URL} does not match its expected checksum")
            tmp.rename(path)
        out[name] = path
    return out


def model_files() -> dict[str, Path]:
    """The ONNX models, downloaded once into rtmlib's cache."""
    from rtmlib.tools.file import download_checkpoint

    return {name: Path(download_checkpoint(url)) for name, url in MODEL_URLS.items()}


def models_manifest(files: dict[str, Path]) -> dict:
    """Sizes let the browser show download progress and detect changed models."""
    models = {name: dict(file=f"{name}.onnx", bytes=path.stat().st_size) for name, path in files.items()}
    version = hashlib.sha256(json.dumps(models, sort_keys=True).encode()).hexdigest()[:12]
    return dict(version=version, models=models)


def web_spec() -> dict:
    """Constants and definitions shared with the browser implementation."""
    return dict(
        detection=dict(score_threshold=pose.DET_SCORE_THRESHOLD, max_persons=pose.MAX_PERSONS),
        keypoints=dict(
            body=measure.BODY, h26_extra=measure.H26_EXTRA, wb_extra=measure.WB_EXTRA, wb_feet=measure.WB_FEET,
            hand_start=measure.HAND_START, hand_chain=list(measure.HAND_CHAIN),
        ),
        measure=dict(
            depth_scale=measure.DEPTH_SCALE,
            min_score_h26=measure.MIN_SCORE_H26, min_score_wb=measure.MIN_SCORE_WB,
            min_score_hand=measure.MIN_SCORE_HAND, min_score_body_wb=measure.MIN_SCORE_BODY_WB,
            border_margin=measure.BORDER_MARGIN, edge_margin_body=measure.EDGE_MARGIN_BODY,
            edge_margin_head=measure.EDGE_MARGIN_HEAD,
            stature_per_head=measure.STATURE_PER_HEAD, stature_per_shoulder=measure.STATURE_PER_SHOULDER,
            neutral_max_deg=measure.NEUTRAL_MAX_DEG, max_thigh_tilt_deg=measure.MAX_THIGH_TILT_DEG,
            chin_nose_range=list(measure.CHIN_NOSE_RANGE), hand_max_curl_deg=measure.HAND_MAX_CURL_DEG,
        ),
        analyze=dict(
            max_side=analyze.MAX_SIDE, small_person_px=analyze.SMALL_PERSON_PX,
            turned_yaw_deg=analyze.TURNED_YAW_DEG, skeleton=[list(pair) for pair in analyze.SKELETON],
            coverage_text=analyze.COVERAGE_TEXT,
        ),
        scoring=dict(
            unusual_z=scoring.UNUSUAL_Z, atypical_z=scoring.ATYPICAL_Z,
            min_ratios_for_score=scoring.MIN_RATIOS_FOR_SCORE, top_deviations=scoring.TOP_DEVIATIONS,
        ),
        ratios=[dict(d, when=r.when) for d, r in zip(analyze.ratio_definitions(), RATIOS)],
        profiles=analyze.profile_definitions(),
        default_profile=DEFAULT_PROFILE,
    )


def export_site(out: Path) -> Path:
    """Write the complete static site to `out` (created or updated in place)."""
    out = Path(out)
    shutil.copytree(STATIC_DIR, out, dirs_exist_ok=True)

    (out / "data").mkdir(exist_ok=True)
    (out / "data" / "spec.json").write_text(json.dumps(web_spec()))
    shutil.copyfile(DATA_DIR / "reference.json", out / "data" / "reference.json")

    models = model_files()
    (out / "models").mkdir(exist_ok=True)
    for name, path in models.items():
        shutil.copyfile(path, out / "models" / f"{name}.onnx")
    (out / "models" / "manifest.json").write_text(json.dumps(models_manifest(models)))

    (out / "vendor" / "ort").mkdir(parents=True, exist_ok=True)
    for name, path in vendor_files().items():
        shutil.copyfile(path, out / "vendor" / "ort" / name)
    return out
