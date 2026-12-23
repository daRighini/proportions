"""Turn raw keypoints into named landmarks and body measurements (in pixels).

Body joints come from the Halpe26 model (more accurate on real photos); chin,
face width, hands and depth come from the whole-body model. Where both models
predict the same joint, their disagreement is used as an error estimate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .pose import PersonPose

# --- keypoint indices -------------------------------------------------------
BODY = dict(
    nose=0, l_eye=1, r_eye=2, l_ear=3, r_ear=4, l_shoulder=5, r_shoulder=6, l_elbow=7, r_elbow=8,
    l_wrist=9, r_wrist=10, l_hip=11, r_hip=12, l_knee=13, r_knee=14, l_ankle=15, r_ankle=16,
)
H26_EXTRA = dict(head_top=17, l_big_toe=20, r_big_toe=21, l_small_toe=22, r_small_toe=23, l_heel=24, r_heel=25)
# COCO-WholeBody: 23..90 face (68 points), 91..111 left hand, 112..132 right hand.
WB_EXTRA = dict(chin=31, face_side_a=23, face_side_b=39)
WB_FEET = dict(l_big_toe=17, l_small_toe=18, l_heel=19, r_big_toe=20, r_small_toe=21, r_heel=22)
HAND_START = dict(l=91, r=112)
HAND_CHAIN = (0, 9, 10, 11, 12)  # wrist, then middle finger MCP, PIP, DIP, tip

# Depth output of the whole-body model is roughly metric; this converts it to a
# fraction of the person's size in pixels (fitted on real photos).
DEPTH_SCALE = 0.6

MIN_SCORE_H26 = 0.5
MIN_SCORE_WB = 0.4
MIN_SCORE_HAND = 0.45
# Body joints must also be confirmed by the whole-body model.
MIN_SCORE_BODY_WB = 0.45
BORDER_MARGIN = 0.012  # fraction of the image's shorter side
# When a limb is cut off by the frame, the pose model tends to place the
# missing joint just inside the edge. Body joints closer to an edge than this
# fraction of the person's height are treated as cut off.
EDGE_MARGIN_BODY = 0.03
# A head top closer to an edge than this fraction of the head height may be
# cropped: the model then reports the head as shorter than it is.
EDGE_MARGIN_HEAD = 0.2
# Rough stature from head height or shoulder width (pipeline medians).
STATURE_PER_HEAD = 7.3
STATURE_PER_SHOULDER = 1 / 0.197

# A limb counts as "neutral" (hanging along the body, so little foreshortening
# is expected) when its segments are within these angles of the body axis.
NEUTRAL_MAX_DEG = dict(upper_arm=30.0, forearm=40.0, thigh=15.0, shank=15.0)
# A thigh whose estimated depth tilt exceeds this is treated as foreshortened
# (typical of sitting facing the camera) even if it looks vertical in 2D.
MAX_THIGH_TILT_DEG = 30.0
# The chin must sit plausibly below the nose; outside this range of
# (head top to chin) / (head top to nose) the chin landmark has failed.
CHIN_NOSE_RANGE = (1.2, 2.3)
# A hand is only measured when its finger chain is close to straight.
HAND_MAX_CURL_DEG = 30.0


@dataclass
class Landmark:
    xy: np.ndarray
    score: float
    z: float | None = None
    ok: bool = True


@dataclass
class Measurement:
    """A length in pixels with the line segments it was measured along."""

    id: str
    px: float
    lines: list[list[float]]  # [x1, y1, x2, y2]
    # Estimated angle of the segment out of the image plane (degrees), if known.
    tilt_deg: float | None = None
    # True when the pose may have foreshortened this length. A possibly short
    # length can still prove "too long", but not "too short".
    maybe_short: bool = False
    # True when the pose makes this length untrustworthy in both directions.
    unreliable: bool = False


@dataclass
class BodyMeasurements:
    landmarks: dict[str, Landmark]
    lengths: dict[str, Measurement] = field(default_factory=dict)
    scale: float | None = None  # approximate body height in px
    yaw_deg: float | None = None  # torso rotation away from the camera
    # Whether the arms hang along the body, and whether the person stands with
    # straight legs under the body (None if the limbs are not visible).
    arms_neutral: bool | None = None
    legs_neutral: bool | None = None
    head_cropped: bool = False
    coverage: str = "partial"
    notes: list[str] = field(default_factory=list)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def _edge_distance(xy: np.ndarray, image_size: tuple[int, int]) -> float:
    w, h = image_size
    return float(min(xy[0], xy[1], w - 1 - xy[0], h - 1 - xy[1]))


def extract_landmarks(p: PersonPose, image_size: tuple[int, int]) -> dict[str, Landmark]:
    """Named landmarks; `ok` is False for low-confidence or out-of-frame points."""
    margin = BORDER_MARGIN * min(image_size)

    def in_frame(xy) -> bool:
        return _edge_distance(xy, image_size) >= margin

    lm: dict[str, Landmark] = {}
    for name, i in BODY.items():
        xy, s = p.h26_xy[i], float(p.h26_score[i])
        lm[name] = Landmark(xy, s, float(p.wb_z[i]), s >= MIN_SCORE_H26 and in_frame(xy))
    for name, i in H26_EXTRA.items():
        xy, s = p.h26_xy[i], float(p.h26_score[i])
        z = float(p.wb_z[WB_FEET[name]]) if name in WB_FEET else None
        lm[name] = Landmark(xy, s, z, s >= MIN_SCORE_H26 and in_frame(xy))
    for name, i in WB_EXTRA.items():
        xy, s = p.wb_xy[i], float(p.wb_score[i])
        lm[name] = Landmark(xy, s, float(p.wb_z[i]), s >= MIN_SCORE_WB and in_frame(xy))
    for side, start in HAND_START.items():
        for j, k in enumerate(HAND_CHAIN):
            xy, s = p.wb_xy[start + k], float(p.wb_score[start + k])
            lm[f"{side}_hand_{j}"] = Landmark(xy, s, float(p.wb_z[start + k]), s >= MIN_SCORE_HAND and in_frame(xy))

    # Reject body joints that hug the frame edge or that the second model does
    # not confirm: both are signs of a joint invented for a cut-off limb.
    sizes = []
    if lm["head_top"].ok and lm["chin"].ok:
        sizes.append(_dist(lm["head_top"].xy, lm["chin"].xy) * STATURE_PER_HEAD)
    if lm["l_shoulder"].ok and lm["r_shoulder"].ok:
        sizes.append(_dist(lm["l_shoulder"].xy, lm["r_shoulder"].xy) * STATURE_PER_SHOULDER)
    body_margin = EDGE_MARGIN_BODY * max(sizes) if sizes else margin
    for name, i in BODY.items():
        if i < 5:
            continue
        if _edge_distance(lm[name].xy, image_size) < body_margin or p.wb_score[i] < MIN_SCORE_BODY_WB:
            lm[name].ok = False
    return lm


def measure(p: PersonPose, image_size: tuple[int, int]) -> BodyMeasurements:
    lm = extract_landmarks(p, image_size)
    out = BodyMeasurements(landmarks=lm)

    def ok(*names: str) -> bool:
        return all(lm[n].ok for n in names)

    def mid(a: str, b: str) -> np.ndarray:
        return (lm[a].xy + lm[b].xy) / 2

    def seg(a, b) -> list[float]:
        a, b = np.asarray(a, float), np.asarray(b, float)
        return [float(a[0]), float(a[1]), float(b[0]), float(b[1])]

    # Body size, used to bring the depth estimate to pixel units.
    torso_ok = ok("l_shoulder", "r_shoulder", "l_hip", "r_hip")
    if torso_ok:
        mid_sh, mid_hip = mid("l_shoulder", "r_shoulder"), mid("l_hip", "r_hip")
        torso = _dist(mid_sh, mid_hip)
        out.scale = torso / 0.30  # torso is about 30% of stature
    elif ok("l_shoulder", "r_shoulder"):
        out.scale = _dist(lm["l_shoulder"].xy, lm["r_shoulder"].xy) / 0.20
    scale = out.scale

    def tilt(a: str, b: str, length: float) -> float | None:
        if scale is None or lm[a].z is None or lm[b].z is None or length <= 0:
            return None
        dz = abs(lm[a].z - lm[b].z) * DEPTH_SCALE * scale
        return float(np.degrees(np.arctan2(dz, length)))

    def add(mid_: str, a: str, b: str) -> Measurement | None:
        if not ok(a, b):
            return None
        length = _dist(lm[a].xy, lm[b].xy)
        if length <= 0:
            return None
        m = Measurement(mid_, length, [seg(lm[a].xy, lm[b].xy)], tilt(a, b, length))
        out.lengths[mid_] = m
        return m

    # --- head -------------------------------------------------------------
    if ok("head_top", "chin", "nose"):
        rel = _dist(lm["head_top"].xy, lm["chin"].xy) / max(_dist(lm["head_top"].xy, lm["nose"].xy), 1e-6)
        if not CHIN_NOSE_RANGE[0] <= rel <= CHIN_NOSE_RANGE[1]:
            lm["chin"].ok = False
            out.notes.append("The chin could not be located reliably, so head-based ratios are omitted.")
    head = add("head_height", "head_top", "chin")
    add("face_width", "face_side_a", "face_side_b")
    if head is not None and _edge_distance(lm["head_top"].xy, image_size) < EDGE_MARGIN_HEAD * head.px:
        out.head_cropped = True
        out.notes.append("The top of the head is at or very near the image edge, so the head may be cropped and "
                         "its height underestimated: the head can be judged too large but not too small.")

    # --- trunk ------------------------------------------------------------
    sw = add("shoulder_width", "l_shoulder", "r_shoulder")
    add("hip_width", "l_hip", "r_hip")
    if sw is not None and sw.tilt_deg is not None:
        out.yaw_deg = sw.tilt_deg
    if torso_ok:
        out.lengths["torso"] = Measurement("torso", torso, [seg(mid_sh, mid_hip)])

    # Distances measured perpendicular to the shoulder line, so that a sideways
    # head tilt or a raised shoulder does not change them much.
    if ok("l_shoulder", "r_shoulder") and sw is not None:
        a, b = lm["l_shoulder"].xy, lm["r_shoulder"].xy
        u = (b - a) / sw.px

        def perp(pt: np.ndarray) -> tuple[float, np.ndarray]:
            foot = a + u * float(np.dot(pt - a, u))
            return _dist(pt, foot), foot

        if lm["chin"].ok:
            dist, foot = perp(lm["chin"].xy)
            out.lengths["neck"] = Measurement("neck", dist, [seg(lm["chin"].xy, foot)])
        if lm["head_top"].ok:
            dist, foot = perp(lm["head_top"].xy)
            out.lengths["head_neck"] = Measurement("head_neck", dist, [seg(lm["head_top"].xy, foot)])

    # --- limbs ------------------------------------------------------------
    for side in ("l", "r"):
        add(f"upper_arm_{side}", f"{side}_shoulder", f"{side}_elbow")
        add(f"forearm_{side}", f"{side}_elbow", f"{side}_wrist")
        add(f"thigh_{side}", f"{side}_hip", f"{side}_knee")
        add(f"shank_{side}", f"{side}_knee", f"{side}_ankle")
        add(f"foot_height_{side}", f"{side}_ankle", f"{side}_heel")
        chain = [f"{side}_hand_{j}" for j in range(len(HAND_CHAIN))]
        if ok(*chain):
            pts = [lm[n].xy for n in chain]
            length = sum(_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
            straight = _dist(pts[0], pts[-1])
            if length > 0:
                m = Measurement(f"hand_{side}", length, [seg(pts[i], pts[i + 1]) for i in range(len(pts) - 1)])
                # A curled hand has a finger path much longer than its chord.
                if np.degrees(np.arccos(np.clip(straight / length, 0, 1))) <= HAND_MAX_CURL_DEG:
                    out.lengths[m.id] = m

    for name in ("upper_arm", "forearm", "hand", "thigh", "shank", "foot_height"):
        _combine_sides(out.lengths, name)

    _add_chains(out)
    _pose_descriptors(out)
    out.coverage = _coverage(out)
    return out


def _pose_descriptors(out: BodyMeasurements) -> None:
    """Classify arms and legs as neutral (hanging along the body) or not."""
    lm, L = out.landmarks, out.lengths
    if "torso" in L:
        x1, y1, x2, y2 = L["torso"].lines[0]
        axis = np.array([x2 - x1, y2 - y1]) / L["torso"].px
    else:
        axis = np.array([0.0, 1.0])

    def angle(a: str, b: str) -> float:
        v = lm[b].xy - lm[a].xy
        return float(np.degrees(np.arccos(np.clip(np.dot(v, axis) / (np.linalg.norm(v) + 1e-9), -1, 1))))

    def neutral(segments: dict[str, tuple[str, str]]) -> bool | None:
        seen, good = False, True
        for side in ("l", "r"):
            for name, (a, b) in segments.items():
                if f"{name}_{side}" in L:
                    seen = True
                    good &= angle(f"{side}_{a}", f"{side}_{b}") <= NEUTRAL_MAX_DEG[name]
        return good if seen else None

    out.arms_neutral = neutral(dict(upper_arm=("shoulder", "elbow"), forearm=("elbow", "wrist")))
    out.legs_neutral = neutral(dict(thigh=("hip", "knee"), shank=("knee", "ankle")))
    if out.legs_neutral:
        tilts = [L[k].tilt_deg for k in ("thigh_l", "thigh_r") if k in L and L[k].tilt_deg is not None]
        if tilts and max(tilts) > MAX_THIGH_TILT_DEG:
            out.legs_neutral = False

    # Which lengths the pose may have foreshortened.
    short = {"neck"}  # a tucked chin or raised shoulders always shorten it
    if out.head_cropped:
        short.add("head_height")
    if out.arms_neutral is False:
        short |= {"upper_arm", "forearm", "arm"}
    if out.legs_neutral is False:
        # Not standing upright (sitting, crouching, mid-stride): the legs, and
        # with them the torso and overall height, may all be foreshortened.
        short |= {"thigh", "shank", "foot_height", "leg", "torso", "head_neck", "stature"}
    for key, m in L.items():
        base = key[:-2] if key.endswith(("_l", "_r")) else key
        m.maybe_short = base in short
    # With flexed hips the hip joints cannot be placed consistently.
    if out.legs_neutral is False and "hip_width" in L:
        L["hip_width"].unreliable = True


def _combine_sides(lengths: dict[str, Measurement], name: str) -> None:
    """Paired limbs: use the longer side, since foreshortening can only shorten."""
    left, right = lengths.get(f"{name}_l"), lengths.get(f"{name}_r")
    sides = [m for m in (left, right) if m is not None]
    if not sides:
        return
    best = max(sides, key=lambda m: m.px)
    lengths[name] = Measurement(name, best.px, best.lines, best.tilt_deg)


def _add_chains(out: BodyMeasurements) -> None:
    """Sums of segments: arm, leg and stature measured along the body."""
    L = out.lengths

    def chain(mid_: str, parts: list[str]) -> None:
        if all(p in L for p in parts):
            ms = [L[p] for p in parts]
            L[mid_] = Measurement(mid_, sum(m.px for m in ms), [line for m in ms for line in m.lines])

    chain("arm", ["upper_arm", "forearm"])
    chain("leg", ["thigh", "shank", "foot_height"])
    chain("stature", ["head_neck", "torso", "leg"])


def _coverage(out: BodyMeasurements) -> str:
    if "stature" in out.lengths:
        return "full_body"
    if "torso" in out.lengths and "head_height" in out.lengths:
        return "upper_body"
    return "partial"
