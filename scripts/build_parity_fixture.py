"""Write tests/fixtures/parity.json: inputs with the results Python computes.

The browser implementation (static/engine) must reproduce these results; see
tests/js/parity.test.js. tests/test_parity.py checks the file still matches the
Python code, so run this script again whenever the analysis changes.

Synthetic figures always go in. Real keypoints are added when the calibration
cache exists (scripts/build_calibration_cache.py).
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from conftest import IMAGE_SIZE, make_person  # noqa: E402

from proportions import server  # noqa: E402
from proportions.analyze import _person_payload  # noqa: E402
from proportions.measure import measure  # noqa: E402
from proportions.pose import PersonPose, detections_to_boxes, select_persons  # noqa: E402
from proportions.reference import load_reference  # noqa: E402
from proportions.web import web_spec  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "parity.json"
CACHE = ROOT / ".cache" / "coco" / "calibration_cache.json"
REAL_CASES = 6
POSE_INPUT = (288, 384)
Z_RANGE = 2.1744869


# --- people ---------------------------------------------------------------------
def pose_to_json(p: PersonPose) -> dict:
    return dict(
        bbox=np.round(p.bbox, 2).tolist(), det_score=round(float(p.det_score), 4),
        wb_xy=np.round(p.wb_xy, 2).tolist(), wb_score=np.round(p.wb_score, 4).tolist(),
        wb_z=np.round(p.wb_z, 4).tolist(),
        h26_xy=np.round(p.h26_xy, 2).tolist(), h26_score=np.round(p.h26_score, 4).tolist(),
    )


def pose_from_json(d: dict) -> PersonPose:
    return PersonPose(np.array(d["bbox"]), d["det_score"], np.array(d["wb_xy"]), np.array(d["wb_score"]),
                      np.array(d["wb_z"]), np.array(d["h26_xy"]), np.array(d["h26_score"]))


def expected_person(case: dict) -> dict:
    pose = pose_from_json(case["pose"])
    m = measure(pose, tuple(case["image_size"]))
    return _person_payload(0, pose, m, load_reference(), case["inv"])


def synthetic_cases() -> list[dict]:
    def case(name, pose, image_size=IMAGE_SIZE, inv=1.0):
        return dict(name=name, image_size=list(image_size), inv=inv, pose=pose_to_json(pose))

    sitting = make_person(thigh_scale=0.4)
    for knee, hip in ((13, 11), (14, 12)):
        sitting.h26_xy[knee, 0] += 90 * np.sign(sitting.h26_xy[hip, 0] - IMAGE_SIZE[0] / 2)
    sitting.wb_xy[:17] = sitting.h26_xy[:17]

    cut = make_person()
    cut_size = (IMAGE_SIZE[0], int(cut.h26_xy[13, 1] + 10))
    for arr in (cut.h26_xy, cut.wb_xy):
        arr[:, 1] = np.minimum(arr[:, 1], cut_size[1] - 6)

    bad_chin = make_person()
    bad_chin.wb_xy[31] = bad_chin.h26_xy[0] + [0, 3]

    turned = make_person()
    turned.wb_z[5] += 0.6  # one shoulder much nearer the camera

    depth_knees = make_person(thigh_scale=0.5)
    depth_knees.wb_z[[13, 14]] += 0.5

    low_scores = make_person()
    low_scores.wb_score[91:] = 0.2  # hands not found
    low_scores.h26_score[[9, 10]] = 0.3  # wrists not found

    return [
        case("typical", make_person()),
        case("long arms", make_person(arm=1.35)),
        case("small head", make_person(head=0.6)),
        case("large head", make_person(head=1.6)),
        case("long legs", make_person(leg=1.7)),
        case("arms raised, short", make_person(arm=0.5, arm_angle_deg=60)),
        case("sitting", sitting),
        case("knees towards camera", depth_knees),
        case("cut below knees", cut, cut_size),
        case("head at top edge", make_person(top_margin=20)),
        case("chin misplaced", bad_chin),
        case("turned", turned),
        case("hands and wrists missing", low_scores),
        case("small person", make_person(stature=150.0, top_margin=30.0)),
        case("downscaled image", make_person(), inv=2.5),
    ]


def real_cases() -> list[dict]:
    if not CACHE.exists():
        print("no calibration cache: real keypoints not included")
        return []
    rows = json.load(open(CACHE))
    picks = [rows[i] for i in np.linspace(0, len(rows) - 1, REAL_CASES).astype(int)]
    out = []
    for n, r in enumerate(picks):
        pose = PersonPose(np.array(r["bbox"]), r["det_score"], np.array(r["wb_xy"]), np.array(r["wb_score"]),
                          np.array(r["wb_z"]), np.array(r["h26_xy"]), np.array(r["h26_score"]))
        out.append(dict(name=f"real photo {n}", image_size=[r["W"], r["H"]], inv=1.0, pose=pose_to_json(pose)))
    # The same person with the frame ending at the hips.
    r = picks[len(picks) // 2]
    hip_y = float(np.mean([r["h26_xy"][11][1], r["h26_xy"][12][1]]))
    cropped = dict(out[len(picks) // 2], name="real photo cut at hips", image_size=[r["W"], int(hip_y)])
    return out + [cropped]


# --- image and tensor steps --------------------------------------------------------
def test_image(width: int, height: int) -> np.ndarray:
    """Deterministic RGB image; tests/js builds the identical one."""
    y, x, c = np.meshgrid(np.arange(height), np.arange(width), np.arange(3), indexing="ij")
    t = (x * 3 + y * 2 + c * 40) % 510
    return np.where(t <= 255, t, 510 - t).astype(np.uint8)


def sample(values: np.ndarray, count: int = 400) -> dict:
    flat = np.asarray(values, dtype=np.float64).ravel()
    idx = np.random.RandomState(0).choice(len(flat), count, replace=False)
    return dict(length=len(flat), mean=float(flat.mean()), index=idx.tolist(), values=np.round(flat[idx], 4).tolist())


def vision_cases() -> dict:
    from rtmlib import YOLOX, RTMPose, RTMPose3d

    det_ns = SimpleNamespace(model_input_size=(640, 640))
    det = []
    for w, h in ((1000, 700), (300, 500), (640, 640)):
        padded, ratio = YOLOX.preprocess(det_ns, test_image(w, h)[:, :, ::-1])
        det.append(dict(size=[w, h], ratio=float(ratio), tensor=sample(padded.transpose(2, 0, 1))))

    crop = []
    for (w, h), bbox in (((900, 1200), [250.5, 100.25, 610.0, 1150.75]), ((640, 480), [-20.0, 30.0, 300.0, 470.0]),
                         ((500, 400), [100.0, 150.0, 480.0, 260.0])):
        ns = SimpleNamespace(model_input_size=POSE_INPUT, mean=(123.675, 116.28, 103.53), std=(58.395, 57.12, 57.375))
        img, center, scale = RTMPose.preprocess(ns, test_image(w, h)[:, :, ::-1], bbox)
        crop.append(dict(size=[w, h], bbox=bbox, center=np.asarray(center, float).tolist(),
                         scale=np.asarray(scale, float).tolist(), tensor=sample(img.transpose(2, 0, 1))))

    rng = np.random.RandomState(1)
    simcc = [np.round(rng.randn(1, 6, n), 3) for n in (24, 30, 20)]
    simcc[0][0, 2] = -1.0  # a keypoint with no positive response
    center, scale = np.array([410.0, 620.0]), np.array([330.0, 440.0])
    ns = SimpleNamespace(model_input_size=POSE_INPUT, z_range=Z_RANGE)
    xy2, score2 = RTMPose.postprocess(ns, [s.copy() for s in simcc[:2]], center, scale)
    k3, score3, _, xy3 = RTMPose3d.postprocess(ns, [s.copy() for s in simcc], center, scale)
    decode = dict(
        outputs=[dict(dims=list(s.shape), data=s.ravel().tolist()) for s in simcc],
        center=center.tolist(), scale=scale.tolist(),
        two_d=dict(xy=xy2[0].tolist(), score=score2[0].tolist()),
        three_d=dict(xy=xy3[0].tolist(), score=score3[0].tolist(), z=k3[0][:, 2].tolist()),
    )

    dets = np.array([[10, 20, 200, 400, 0.9], [-30, 5, 100, 90, 0.4], [50, 60, 640, 700, 0.7], [0, 0, 30, 40, 0.95],
                     [300, 100, 500, 600, 0.55]], dtype=np.float32)
    ratio, width, height = 0.64, 900, 1000
    boxes, scores = detections_to_boxes(dets.copy(), ratio, width, height)
    kept_boxes, kept_scores = select_persons(boxes, scores, 0.5, 3)
    detections = dict(
        dets=dets.ravel().tolist(), ratio=ratio, width=width, height=height, threshold=0.5, max_persons=3,
        boxes=boxes.tolist(), scores=scores.tolist(), kept_boxes=kept_boxes.tolist(), kept_scores=kept_scores.tolist(),
    )
    return dict(det_input=det, crop_input=crop, decode=decode, detections=detections)


def expected_compare(cases: list[dict]) -> dict:
    items = [c["expected"]["ratios"] for c in cases[:4]] + [cases[8]["expected"]["ratios"]]
    request = server.CompareRequest(items=items)
    return dict(items=items, expected=server.compare(request))


def build() -> dict:
    cases = synthetic_cases() + real_cases()
    for c in cases:
        c["expected"] = expected_person(c)
    return dict(spec=web_spec(), cases=cases, compare=expected_compare(cases), vision=vision_cases())


if __name__ == "__main__":
    fixture = build()
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(fixture, separators=(",", ":")))
    print(f"wrote {FIXTURE} ({FIXTURE.stat().st_size / 1e3:.0f} kB, {len(fixture['cases'])} people)")
