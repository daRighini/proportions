"""Image in, structured proportion analysis out."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps

from .measure import BodyMeasurements, measure
from .pose import PersonPose, PoseEstimator, get_estimator
from .ratios import RATIOS, RatioValue, compute_ratios
from .reference import DEFAULT_PROFILE, PROFILES, Reference, load_reference
from .scoring import ATYPICAL_Z, UNUSUAL_Z, ProfileScore, score_profile

MAX_SIDE = 2560  # larger images are downscaled for inference
SMALL_PERSON_PX = 200
TURNED_YAW_DEG = 30.0

SKELETON = (
    ("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"),
    ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
    ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
    ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
    ("l_ankle", "l_heel"), ("r_ankle", "r_heel"), ("l_heel", "l_big_toe"), ("r_heel", "r_big_toe"),
    ("head_top", "chin"),
)
COVERAGE_TEXT = {
    "full_body": "Full body visible",
    "upper_body": "Upper body only: leg and height ratios are not available",
    "partial": "Too little of the body is visible for most ratios",
}


class ImageError(ValueError):
    pass


def decode_image(data: bytes) -> tuple[np.ndarray, float]:
    """Decode to BGR. Returns the image and the factor it was downscaled by."""
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            background = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, img)
        img = img.convert("RGB")
    except Exception as exc:
        raise ImageError("The file could not be read as an image.") from exc
    scale = min(1.0, MAX_SIDE / max(img.size))
    if scale < 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    return np.ascontiguousarray(np.asarray(img)[:, :, ::-1]), scale


def ratio_definitions() -> list[dict]:
    return [
        dict(id=r.id, label=r.label, group=r.group, description=r.description, numerator=r.numerator,
             denominator=r.denominator, low_text=r.low_text, high_text=r.high_text)
        for r in RATIOS
    ]


def profile_definitions() -> list[dict]:
    return [dict(id=k, label=label, description=desc) for k, (label, desc) in PROFILES.items()]


def _profile_payload(ps: ProfileScore, reference: Reference) -> dict:
    ratios = {}
    for s in ps.ratios:
        low, high = s.ref.typical_range
        ratios[s.value.definition.id] = dict(
            z=round(s.z, 2), status=s.status, median=round(s.ref.median, 4), low=round(low, 4), high=round(high, 4),
            survey=reference.anthropometric(s.value.definition.id, ps.profile),
        )
    return dict(
        score=ps.score, verdict=ps.verdict,
        percentile=None if ps.percentile is None else round(ps.percentile, 4),
        deviation=None if ps.deviation is None else round(ps.deviation, 3),
        ratios=ratios,
    )


def score_all_profiles(values: list[RatioValue], reference: Reference) -> tuple[dict, str | None]:
    scores = {p: score_profile(values, reference, p) for p in PROFILES}
    payload = {p: _profile_payload(s, reference) for p, s in scores.items()}
    scored = {p: s.deviation for p, s in scores.items() if s.deviation is not None}
    best = min(scored, key=scored.get) if scored else None
    return payload, best


def _person_payload(index: int, pose: PersonPose, m: BodyMeasurements, reference: Reference, inv: float) -> dict:
    values = compute_ratios(m)
    profiles, best = score_all_profiles(values, reference)

    notes = list(m.notes)
    height_px = float(pose.bbox[3] - pose.bbox[1]) * inv
    if height_px < SMALL_PERSON_PX:
        notes.append(f"The person is small in the image ({height_px:.0f} px tall), so measurements are less precise.")
    if m.yaw_deg is not None and m.yaw_deg > TURNED_YAW_DEG:
        notes.append("The body appears turned away from the camera; shoulder and hip widths may read narrow.")
    if m.legs_neutral is False:
        notes.append("The person is not standing upright with straight legs (sitting, crouching or mid-stride), so "
                     "height, leg and torso lengths may be foreshortened. Only deviations that foreshortening "
                     "cannot explain are reported.")
    if m.arms_neutral is False:
        notes.append("The arms are not hanging along the body, so they may be foreshortened: arms can be judged "
                     "too long but not too short.")

    def line(l):
        return [round(v * inv, 1) for v in l]

    lm = m.landmarks
    return dict(
        index=index,
        bbox=[round(float(v) * inv, 1) for v in pose.bbox],
        det_score=round(pose.det_score, 3),
        coverage=m.coverage, coverage_text=COVERAGE_TEXT[m.coverage],
        pose=dict(arms_neutral=m.arms_neutral, legs_neutral=m.legs_neutral,
                  yaw_deg=None if m.yaw_deg is None else round(m.yaw_deg, 1)),
        notes=notes,
        skeleton=[line([*lm[a].xy, *lm[b].xy]) for a, b in SKELETON if lm[a].ok and lm[b].ok],
        measurements={k: dict(px=round(v.px * inv, 1), lines=[line(l) for l in v.lines]) for k, v in m.lengths.items()},
        ratios=[dict(id=v.definition.id, value=round(v.value, 4), low_ok=v.low_ok, high_ok=v.high_ok) for v in values],
        profiles=profiles, best_profile=best,
    )


def analyze_image(data: bytes, estimator: PoseEstimator | None = None) -> dict:
    """Analyse an encoded image and return a JSON-serialisable result."""
    image, scale = decode_image(data)
    inv = 1.0 / scale
    estimator = estimator or get_estimator()
    reference = load_reference()
    poses = estimator.estimate(image)
    h, w = image.shape[:2]
    persons = [_person_payload(i, p, measure(p, (w, h)), reference, inv) for i, p in enumerate(poses)]
    return dict(
        image=dict(width=round(w * inv), height=round(h * inv)),
        person_detected=bool(persons),
        persons=persons,
        default_profile=DEFAULT_PROFILE,
        thresholds=dict(unusual=UNUSUAL_Z, atypical=ATYPICAL_Z),
    )
