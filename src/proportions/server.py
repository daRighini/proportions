"""Local web app: upload images, get proportion analyses."""

from __future__ import annotations

import argparse
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .analyze import ImageError, analyze_image, profile_definitions, ratio_definitions, score_all_profiles
from .pose import get_estimator
from .ratios import RATIO_BY_ID, RatioValue
from .reference import DEFAULT_PROFILE, load_reference
from .scoring import ATYPICAL_Z, UNUSUAL_Z

STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 40 * 1024 * 1024

_models = dict(ready=False, error=None, device=None)


def _load_models() -> None:
    try:
        _models["device"] = get_estimator().device
        _models["ready"] = True
    except Exception as exc:  # surfaced to the UI through /api/meta
        _models["error"] = f"{type(exc).__name__}: {exc}"


@asynccontextmanager
async def _lifespan(_: FastAPI):
    # Load models in the background so the page is reachable immediately.
    threading.Thread(target=_load_models, daemon=True).start()
    yield


app = FastAPI(title="Proportions", docs_url=None, redoc_url=None, lifespan=_lifespan)


@app.get("/api/meta")
def meta() -> dict:
    ref = load_reference()
    return dict(
        ratios=ratio_definitions(), profiles=profile_definitions(), default_profile=DEFAULT_PROFILE,
        thresholds=dict(unusual=UNUSUAL_Z, atypical=ATYPICAL_Z),
        models=_models, calibration=ref.meta,
    )


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...)) -> dict:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The image is larger than 40 MB.")
    if _models["error"]:
        raise HTTPException(503, f"The models could not be loaded: {_models['error']}")
    try:
        return analyze_image(data)
    except ImageError as exc:
        raise HTTPException(400, str(exc)) from exc


class RatioInput(BaseModel):
    id: str
    value: float
    low_ok: bool = True
    high_ok: bool = True


class CompareRequest(BaseModel):
    items: list[list[RatioInput]]


@app.post("/api/compare")
def compare(req: CompareRequest) -> dict:
    """Re-score several people using only the ratios measured in all of them,
    so that images with different framing are ranked on equal terms."""
    known = [[r for r in item if r.id in RATIO_BY_ID and np.isfinite(r.value) and r.value > 0] for item in req.items]
    common = set.intersection(*[{r.id for r in item} for item in known]) if known else set()
    ref = load_reference()
    results = []
    for item in known:
        values = [RatioValue(RATIO_BY_ID[r.id], r.value, r.low_ok, r.high_ok) for r in item if r.id in common]
        profiles, _ = score_all_profiles(values, ref)
        results.append({p: dict(score=v["score"], verdict=v["verdict"], percentile=v["percentile"])
                        for p, v in profiles.items()})
    return dict(common=[r for r in RATIO_BY_ID if r in common], results=results)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Proportions web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(f"Proportions is starting at http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
