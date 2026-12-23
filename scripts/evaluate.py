"""Measure false alarms and sensitivity of the analysis on real photographs.

Run scripts/prepare_data.py first. Three questions are answered:

1. How often are real people flagged? (upright people, other poses, cropped
   framings)
2. How often are controlled distortions of real photos flagged? (legs, torso
   and head scaled; image squashed or stretched)
3. How often does an original rank above its distorted copy?
"""

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from proportions.measure import measure
from proportions.pose import get_estimator
from proportions.ratios import compute_ratios
from proportions.reference import PROFILES, load_reference
from proportions.scoring import score_profile

COCO = Path(__file__).resolve().parents[1] / ".cache" / "coco"
N_DISTORT = 300


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def keypoints(item) -> np.ndarray:
    return np.array(item["kpts"], float).reshape(17, 3)[:, :2]


def run(items, transform=None):
    """Analyse the annotated person in each photo, optionally after a transform."""
    est, ref, out = get_estimator(), load_reference(), []
    for item in items:
        img = cv2.imread(str(COCO / "images" / item["file"]))
        x, y, w, h = item["bbox"]
        box = [x, y, x + w, y + h]
        if transform is not None:
            img, box = transform(img, box, item)
            if img is None:
                continue
        boxes, scores = est.detect(img)
        keep = scores >= 0.5
        boxes, scores = boxes[keep], scores[keep]
        overlaps = [iou(b, box) for b in boxes]
        if not overlaps or max(overlaps) < 0.5:
            continue
        j = int(np.argmax(overlaps))
        m = measure(est.estimate_boxes(img, boxes[j : j + 1], scores[j : j + 1])[0], (img.shape[1], img.shape[0]))
        values = compute_ratios(m)
        out.append(dict(item=item, m=m, values=values, ps=score_profile(values, ref, "adult")))
    return out


def key(r) -> str:
    return f"{r['item']['file']}{r['item']['bbox']}"


def heads_tall(r) -> float | None:
    return next((s.value.value for s in r["ps"].ratios if s.value.definition.id == "heads_tall"), None)


def rates(results) -> tuple[int, list[float], float]:
    scored = [r for r in results if r["ps"].score is not None]
    verdicts = [r["ps"].verdict for r in scored]
    share = [100 * verdicts.count(v) / max(1, len(scored)) for v in ("typical", "unusual", "atypical")]
    return len(scored), share, float(np.median([r["ps"].score for r in scored])) if scored else float("nan")


# --- transforms ---------------------------------------------------------------
def stretch_rows(img, box, y0, y1, f):
    """Scale image rows [y0, y1) vertically by f; rows below move accordingly."""
    h, w = img.shape[:2]
    y0, y1 = int(np.clip(y0, 0, h)), int(np.clip(y1, 0, h))
    if y1 - y0 < 4:
        return None, None
    mid = cv2.resize(img[y0:y1], (w, max(1, round((y1 - y0) * f))), interpolation=cv2.INTER_CUBIC)
    shift = mid.shape[0] - (y1 - y0)

    def move(y):
        return y if y <= y0 else (y0 + (y - y0) * f if y < y1 else y + shift)

    return np.vstack([img[:y0], mid, img[y1:]]), [box[0], move(box[1]), box[2], move(box[3])]


def legs(f):
    return lambda img, box, it: stretch_rows(img, box, keypoints(it)[[11, 12], 1].mean(), img.shape[0], f)


def torso(f):
    return lambda img, box, it: stretch_rows(
        img, box, keypoints(it)[[5, 6], 1].mean(), keypoints(it)[[11, 12], 1].mean(), f)


def image_height(f):
    return lambda img, box, it: stretch_rows(img, box, 0, img.shape[0], f)


def head(f):
    """Scale everything above the neck uniformly about the neck."""

    def transform(img, box, it):
        k = keypoints(it)
        w = img.shape[1]
        neck_y = int(k[0, 1] + 0.62 * (k[[5, 6], 1].mean() - k[0, 1]))
        neck_x = k[[5, 6], 0].mean()
        if neck_y < 8:
            return None, None
        big = cv2.resize(img[:neck_y], (round(w * f), max(2, round(neck_y * f))), interpolation=cv2.INTER_CUBIC)
        left = round(neck_x * f - neck_x)  # keeps the neck at the same x
        pad_l, pad_r = max(0, -left), max(0, left + w - big.shape[1])
        big = cv2.copyMakeBorder(big, 0, 0, pad_l, pad_r, cv2.BORDER_REPLICATE)
        strip = big[:, left + pad_l : left + pad_l + w]
        shift = strip.shape[0] - neck_y
        top = box[1] * f if box[1] < neck_y else box[1] + shift
        return np.vstack([strip, img[neck_y:]]), [box[0], top, box[2], box[3] + shift]

    return transform


def cut_below(joints_a, joints_b, t):
    """Crop the image at a height between two joint pairs (t=0 at a, 1 at b)."""

    def transform(img, box, it):
        k = keypoints(it)
        y = int(k[joints_a, 1].mean() + t * (k[joints_b, 1].mean() - k[joints_a, 1].mean()))
        if y < 40 or y >= img.shape[0]:
            return None, None
        return img[:y], [box[0], box[1], box[2], min(box[3], y)]

    return transform


def cut_above(f):
    """Start the image f nose-to-shoulder distances above the nose."""

    def transform(img, box, it):
        k = keypoints(it)
        y = int(max(0, k[0, 1] - f * (k[[5, 6], 1].mean() - k[0, 1])))
        return img[y:], [box[0], max(0, box[1] - y), box[2], box[3] - y]

    return transform


SHOULDERS, HIPS, KNEES, ANKLES = [5, 6], [11, 12], [13, 14], [15, 16]
FRAMINGS = [
    ("cut at mid-shin", cut_below(KNEES, ANKLES, 0.5)),
    ("cut at mid-thigh", cut_below(HIPS, KNEES, 0.5)),
    ("cut just below hips", cut_below(HIPS, KNEES, 0.15)),
    ("cut at mid-torso (bust)", cut_below(SHOULDERS, HIPS, 0.55)),
    ("top edge just above head", cut_above(1.25)),
    ("top edge cuts into head", cut_above(0.75)),
]
DISTORTIONS = [
    ("legs x1.25", legs(1.25)), ("legs x1.40", legs(1.40)), ("legs x1.60", legs(1.60)),
    ("legs x0.80", legs(0.80)), ("legs x0.65", legs(0.65)),
    ("torso x1.30", torso(1.30)), ("torso x0.70", torso(0.70)),
    ("head x1.25", head(1.25)), ("head x1.40", head(1.40)), ("head x1.60", head(1.60)),
    ("head x0.80", head(0.80)), ("head x0.65", head(0.65)),
    ("image height x1.25", image_height(1.25)), ("image height x0.80", image_height(0.80)),
]


def main():
    cut = load_reference().meta["adult_heads_tall_cut"]
    upright = run(json.load(open(COCO / "upright.json")))
    others = run(json.load(open(COCO / "other_poses.json")))
    adults = [r for r in upright if (heads_tall(r) or 0) >= cut]
    children = [r for r in upright if (heads_tall(r) or cut) < cut]

    print("REAL PHOTOS, adult reference                          n  typical unusual atypical  median score")
    for name, res in [("upright, adult-proportioned (calibration set)", adults),
                      (f"upright, child-proportioned (under {cut:.2f} heads)", children),
                      ("other poses (sitting, crouching, action)", others)]:
        n, share, score = rates(res)
        print(f"  {name:48s} {n:4d}   {share[0]:5.1f}%  {share[1]:5.1f}%  {share[2]:5.1f}%     {score:3.0f}")
    print(f"  other poses with too few judgeable ratios to score: {sum(r['ps'].score is None for r in others)}")

    ref, best_fit, typical = load_reference(), Counter(), 0
    scored_children = [r for r in children if r["ps"].score is not None]
    for r in scored_children:
        by_profile = {p: score_profile(r["values"], ref, p) for p in PROFILES}
        best = min(by_profile, key=lambda p: by_profile[p].deviation)
        best_fit[best] += 1
        typical += by_profile[best].verdict == "typical"
    print(f"  child-proportioned people against their best-fitting reference: "
          f"{100 * typical / len(scored_children):.1f}% typical; best fits {dict(best_fit)}")

    items = [r["item"] for r in adults][:N_DISTORT]
    print(f"\nFRAMING, {len(items)} real adults cropped              n  typical unusual atypical  coverage detected")
    for name, tf in FRAMINGS:
        res = run(items, tf)
        n, share, _ = rates(res)
        coverage = dict(Counter(r["m"].coverage for r in res))
        print(f"  {name:36s} {n:4d}   {share[0]:5.1f}%  {share[1]:5.1f}%  {share[2]:5.1f}%   {coverage}")

    clean = [r for r in adults if r["m"].legs_neutral and r["m"].coverage == "full_body" and r["ps"].score is not None]
    clean = clean[:N_DISTORT]
    base = {key(r): r["ps"].score for r in clean}
    n, share, score = rates(clean)
    print(f"\nDISTORTED REAL PHOTOS, {len(clean)} standing adults    flagged  atypical  median score  original ranked higher")
    print(f"  {'undistorted':22s} {n:4d}              {share[1] + share[2]:5.1f}%   {share[2]:5.1f}%      {score:3.0f}")
    for name, tf in DISTORTIONS:
        res = [r for r in run([r["item"] for r in clean], tf) if r["ps"].score is not None]
        n, share, score = rates(res)
        wins = np.mean([(base[key(r)] > r["ps"].score) + 0.5 * (base[key(r)] == r["ps"].score) for r in res])
        print(f"  {name:22s} {n:4d}              {share[1] + share[2]:5.1f}%   {share[2]:5.1f}%      {score:3.0f}"
              f"            {100 * wins:5.1f}%")


if __name__ == "__main__":
    main()
