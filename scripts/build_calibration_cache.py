"""Run the pose models over the upright real people and cache raw keypoints.

The cache is what reference ranges are calibrated from. Run
scripts/prepare_data.py first.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from proportions.pose import PoseEstimator

ROOT = Path(__file__).resolve().parents[1] / ".cache" / "coco"


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main():
    items = json.load(open(ROOT / "upright.json"))
    est = PoseEstimator()
    rows, t0 = [], time.time()
    for n, item in enumerate(items):
        img = cv2.imread(str(ROOT / "images" / item["file"]))
        if img is None:
            print("missing", item["file"], flush=True)
            continue
        x, y, w, h = item["bbox"]
        gt_box = [x, y, x + w, y + h]
        boxes, scores = est.detect(img)
        keep = scores >= 0.5
        boxes, scores = boxes[keep], scores[keep]
        ious = [iou(b, gt_box) for b in boxes]
        if not ious or max(ious) < 0.6:
            print("no match", item["file"], flush=True)
            continue
        j = int(np.argmax(ious))
        best = est.estimate_boxes(img, boxes[j : j + 1], scores[j : j + 1])[0]
        rows.append(
            dict(
                file=item["file"], image_id=item["image_id"], W=item["W"], H=item["H"],
                bbox=best.bbox.tolist(), det_score=best.det_score,
                wb_xy=best.wb_xy.tolist(), wb_score=best.wb_score.tolist(), wb_z=best.wb_z.tolist(),
                h26_xy=best.h26_xy.tolist(), h26_score=best.h26_score.tolist(),
            )
        )
        if n % 25 == 0:
            print(f"{n}/{len(items)} {time.time() - t0:.0f}s kept={len(rows)}", flush=True)
    json.dump(rows, open(ROOT / "calibration_cache.json", "w"))
    print("done", len(rows), "of", len(items), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
