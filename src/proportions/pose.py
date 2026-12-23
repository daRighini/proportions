"""Person detection and keypoint estimation.

Three ONNX models are run per image:

* a person detector (YOLOX-m trained on HumanArt + COCO),
* RTMW3D-x, a whole-body model giving 133 keypoints (body, feet, face contour,
  hands) plus a relative depth per keypoint,
* RTMPose-x Halpe26, used for its top-of-head keypoint.
"""

from __future__ import annotations

import contextlib
import io
import os
import threading
from dataclasses import dataclass

import numpy as np

_BASE = "https://download.openmmlab.com/mmpose/v1/projects/"
DET_MODEL = _BASE + "rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip"
WHOLEBODY_MODEL = (
    "https://huggingface.co/Soykaf/RTMW3D-x/resolve/main/onnx/"
    "rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx"
)
HALPE_MODEL = (
    _BASE
    + "rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip"
)

DET_SCORE_THRESHOLD = 0.5
MAX_PERSONS = 6


@dataclass
class PersonPose:
    """Raw model output for one detected person, in image pixel coordinates."""

    bbox: np.ndarray  # (4,) x1, y1, x2, y2
    det_score: float
    wb_xy: np.ndarray  # (133, 2) COCO-WholeBody keypoints
    wb_score: np.ndarray  # (133,)
    wb_z: np.ndarray  # (133,) root-relative depth, model units
    h26_xy: np.ndarray  # (26, 2) Halpe26 keypoints
    h26_score: np.ndarray  # (26,)


def detections_to_boxes(dets: np.ndarray, ratio: float, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Detector output rows (x1, y1, x2, y2, score) to boxes in image
    coordinates and scores, highest score first."""
    dets = np.asarray(dets, dtype=np.float32)
    dets = dets.reshape(-1, dets.shape[-1])
    if dets.shape[-1] != 5:
        raise RuntimeError(f"unexpected detector output shape {dets.shape}")
    boxes, scores = dets[:, :4] / ratio, dets[:, 4]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height - 1)
    order = np.argsort(-scores)
    return boxes[order], scores[order]


def select_persons(
    boxes: np.ndarray, scores: np.ndarray, score_threshold: float, max_persons: int
) -> tuple[np.ndarray, np.ndarray]:
    """Confident detections, largest person first."""
    keep = scores >= score_threshold
    boxes, scores = boxes[keep], scores[keep]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-area, kind="stable")[:max_persons]
    return boxes[order], scores[order]


class PoseEstimator:
    """Loads the models once and runs them on BGR images."""

    def __init__(self, device: str | None = None):
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        requested = (device or os.environ.get("PROPORTIONS_DEVICE", "auto")).lower()
        if requested == "auto":
            requested = "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
        if requested.startswith("cuda") and hasattr(ort, "preload_dlls"):
            # Make the pip-installed CUDA/cuDNN libraries visible to onnxruntime.
            with contextlib.suppress(Exception):
                ort.preload_dlls()
        try:
            self._load(requested)
        except Exception:
            if requested == "cpu":
                raise
            self._load("cpu")
        # onnxruntime silently falls back to CPU if CUDA cannot be initialised.
        active = self._wb.session.get_providers()[0]
        self.device = "cuda" if active == "CUDAExecutionProvider" else "cpu"
        self._lock = threading.Lock()

    def _load(self, device: str) -> None:
        from rtmlib import YOLOX, RTMPose, RTMPose3d

        kwargs = dict(backend="onnxruntime", device=device)
        # rtmlib prints a line per model load; keep the console clean.
        with contextlib.redirect_stdout(io.StringIO()):
            self._det = YOLOX(DET_MODEL, model_input_size=(640, 640), **kwargs)
            self._wb = RTMPose3d(WHOLEBODY_MODEL, model_input_size=(288, 384), **kwargs)
            self._h26 = RTMPose(HALPE_MODEL, model_input_size=(288, 384), **kwargs)

    def detect(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return person boxes (n, 4) and scores (n,), highest score first."""
        inp, ratio = self._det.preprocess(image)
        dets = self._det.inference(inp)[0]
        return detections_to_boxes(dets, ratio, image.shape[1], image.shape[0])

    def estimate(
        self,
        image: np.ndarray,
        score_threshold: float = DET_SCORE_THRESHOLD,
        max_persons: int = MAX_PERSONS,
    ) -> list[PersonPose]:
        """Detect people and estimate keypoints, largest person first."""
        with self._lock:
            boxes, scores = self.detect(image)
        return self.estimate_boxes(image, *select_persons(boxes, scores, score_threshold, max_persons))

    def estimate_boxes(self, image: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> list[PersonPose]:
        """Estimate keypoints for the given person boxes."""
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        if len(boxes) == 0:
            return []
        with self._lock:
            kpts3d, wb_score, _, wb_xy = self._wb(image, bboxes=boxes.tolist())
            h26_xy, h26_score = self._h26(image, bboxes=boxes.tolist())
        return [
            PersonPose(
                bbox=boxes[i],
                det_score=float(scores[i]),
                wb_xy=np.asarray(wb_xy[i], dtype=float),
                wb_score=np.asarray(wb_score[i], dtype=float),
                wb_z=np.asarray(kpts3d[i][:, 2], dtype=float),
                h26_xy=np.asarray(h26_xy[i], dtype=float),
                h26_score=np.asarray(h26_score[i], dtype=float),
            )
            for i in range(len(boxes))
        ]


_estimator: PoseEstimator | None = None
_estimator_lock = threading.Lock()


def get_estimator() -> PoseEstimator:
    """Process-wide estimator, created on first use."""
    global _estimator
    with _estimator_lock:
        if _estimator is None:
            _estimator = PoseEstimator()
        return _estimator
