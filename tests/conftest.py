"""A synthetic standing figure with adjustable proportions and pose."""

import numpy as np
import pytest

from proportions.measure import BODY, H26_EXTRA, HAND_CHAIN, HAND_START, WB_EXTRA, WB_FEET
from proportions.pose import PersonPose

IMAGE_SIZE = (1400, 1800)


def make_person(
    *, arm=1.0, leg=1.0, head=1.0, arm_angle_deg=0.0, thigh_scale=1.0, top_margin=100.0, image_size=IMAGE_SIZE,
    stature=1100.0,
) -> PersonPose:
    """Front-facing person built from typical measured ratios.

    `arm`, `leg` and `head` scale those parts. `arm_angle_deg` swings both arms
    away from the body, `thigh_scale` shortens the thighs as when sitting, and
    `top_margin` is the gap between the head top and the image's top edge.
    """
    cx = image_size[0] / 2
    head_h = stature / 7.34 * head
    chin_y = top_margin + head_h
    shoulder_y = chin_y + 0.43 * stature / 7.34
    shoulder_w = 1.42 * stature / 7.34
    hip_y = shoulder_y + shoulder_w / 0.64
    hip_w = 0.64 * shoulder_w
    thigh, shank, foot = 258.0 * leg * thigh_scale, 249.0 * leg, 44.0
    upper, fore, hand = 184.5 * arm, 159.5 * arm, 0.63 * stature / 7.34

    pts: dict[str, tuple[float, float]] = dict(
        head_top=(cx, top_margin), chin=(cx, chin_y), nose=(cx, top_margin + head_h / 1.6),
        face_side_a=(cx - 0.325 * head_h, top_margin + 0.6 * head_h),
        face_side_b=(cx + 0.325 * head_h, top_margin + 0.6 * head_h),
        l_eye=(cx + 0.15 * head_h, top_margin + 0.5 * head_h), r_eye=(cx - 0.15 * head_h, top_margin + 0.5 * head_h),
        l_ear=(cx + 0.32 * head_h, top_margin + 0.55 * head_h), r_ear=(cx - 0.32 * head_h, top_margin + 0.55 * head_h),
    )
    a = np.radians(arm_angle_deg)
    for side, sign in (("l", 1), ("r", -1)):
        sx, hx = cx + sign * shoulder_w / 2, cx + sign * hip_w / 2
        out = np.array([sign * np.sin(a), np.cos(a)])  # arm direction
        shoulder = np.array([sx, shoulder_y])
        elbow, wrist = shoulder + out * upper, shoulder + out * (upper + fore)
        pts[f"{side}_shoulder"], pts[f"{side}_elbow"], pts[f"{side}_wrist"] = tuple(shoulder), tuple(elbow), tuple(wrist)
        for j in range(len(HAND_CHAIN)):
            pts[f"{side}_hand_{j}"] = tuple(wrist + out * hand * j / (len(HAND_CHAIN) - 1))
        knee_y = hip_y + thigh
        pts[f"{side}_hip"], pts[f"{side}_knee"] = (hx, hip_y), (hx, knee_y)
        pts[f"{side}_ankle"], pts[f"{side}_heel"] = (hx, knee_y + shank), (hx, knee_y + shank + foot)
        pts[f"{side}_big_toe"] = (hx + sign * 30, knee_y + shank + foot)
        pts[f"{side}_small_toe"] = (hx + sign * 45, knee_y + shank + foot)

    wb_xy, h26_xy = np.zeros((133, 2)), np.zeros((26, 2))
    for name, i in BODY.items():
        wb_xy[i] = h26_xy[i] = pts[name]
    for name, i in H26_EXTRA.items():
        h26_xy[i] = pts[name]
    for name, i in WB_FEET.items():
        wb_xy[i] = pts[name]
    for name, i in WB_EXTRA.items():
        wb_xy[i] = pts[name]
    for side, start in HAND_START.items():
        for j, k in enumerate(HAND_CHAIN):
            wb_xy[start + k] = pts[f"{side}_hand_{j}"]
    box = np.array([cx - 300, top_margin, cx + 300, hip_y + thigh + shank + foot])
    return PersonPose(box, 0.95, wb_xy, np.full(133, 0.9), np.zeros(133), h26_xy, np.full(26, 0.9))


@pytest.fixture
def person_factory():
    return make_person
