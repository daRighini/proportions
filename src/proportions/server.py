"""Local web server for the browser app, plus an optional HTTP API.

The analysis itself runs in the browser (see ``static/engine``). This server
hands out the site, the models and the runtime. The ``/api`` routes run the
same analysis in Python and are used to check the two implementations agree.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import web
from .analyze import ImageError, analyze_image, profile_definitions, ratio_definitions, score_all_profiles
from .pose import get_estimator
from .ratios import RATIO_BY_ID, RatioValue
from .reference import DATA_DIR, DEFAULT_PROFILE, load_reference
from .scoring import ATYPICAL_Z, UNUSUAL_Z

MAX_UPLOAD_BYTES = 40 * 1024 * 1024

app = FastAPI(title="Proportions", docs_url=None, redoc_url=None)


@app.middleware("http")
async def _cross_origin_isolation(request, call_next):
    # Lets the browser use multi-threaded WebAssembly when WebGPU is missing.
    response = await call_next(request)
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    return response


# --- files for the browser app ---------------------------------------------------
@app.get("/data/spec.json")
def spec() -> dict:
    return web.web_spec()


@app.get("/data/reference.json")
def reference() -> FileResponse:
    return FileResponse(DATA_DIR / "reference.json")


@app.get("/models/manifest.json")
def models_manifest() -> dict:
    return web.models_manifest(web.model_files())


@app.get("/models/{name}.onnx")
def model(name: str) -> FileResponse:
    files = web.model_files()
    if name not in files:
        raise HTTPException(404)
    return FileResponse(files[name], media_type="application/octet-stream")


@app.get("/vendor/ort/{name}")
def runtime(name: str) -> FileResponse:
    files = web.vendor_files()
    if name not in files:
        raise HTTPException(404)
    return FileResponse(files[name])


# --- optional API: the same analysis, run in Python ---------------------------------
@app.get("/api/meta")
def meta() -> dict:
    return dict(
        ratios=ratio_definitions(), profiles=profile_definitions(), default_profile=DEFAULT_PROFILE,
        thresholds=dict(unusual=UNUSUAL_Z, atypical=ATYPICAL_Z), calibration=load_reference().meta,
    )


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...)) -> dict:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The image is larger than 40 MB.")
    try:
        estimator = get_estimator()  # loads the models on first use
    except Exception as exc:
        raise HTTPException(503, f"The models could not be loaded: {type(exc).__name__}: {exc}") from exc
    try:
        return analyze_image(data, estimator)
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


app.mount("/", StaticFiles(directory=web.STATIC_DIR, html=True), name="site")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the Proportions web app, or export it as a static site.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    commands = parser.add_subparsers(dest="command")
    export = commands.add_parser("export", help="write the complete static site to a directory")
    export.add_argument("out", type=Path, help="directory to create or update")
    args = parser.parse_args()

    print("Preparing models and runtime (downloaded on first use)...", flush=True)
    if args.command == "export":
        out = web.export_site(args.out)
        size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
        print(f"Static site written to {out} ({size / 1e6:.0f} MB). Serve it with any web server over HTTPS.")
        return

    import uvicorn

    web.model_files(), web.vendor_files()
    print(f"Proportions is running at http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
