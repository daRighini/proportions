"""Compare measured ratios with a reference profile and summarise the result."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ratios import RatioValue
from .reference import Reference, RatioReference

# |z| thresholds: about 5% of real photos exceed the first and 1% the second,
# for any single ratio.
UNUSUAL_Z = 2.0
ATYPICAL_Z = 3.0
MIN_RATIOS_FOR_SCORE = 3
TOP_DEVIATIONS = 3


def z_score(value: float, ref: RatioReference) -> float:
    """Signed deviation in tolerance units; tolerance differs by direction."""
    d = float(np.log(value / ref.median))
    return d / (ref.sigma_low if d < 0 else ref.sigma_high)


def status_of(z: float, low_ok: bool = True, high_ok: bool = True) -> str:
    """"inconclusive" when the ratio cannot be judged at all in this pose, or
    when the pose could explain a deviation in this direction."""
    if not (low_ok or high_ok) or (abs(z) >= UNUSUAL_Z and not (low_ok if z < 0 else high_ok)):
        return "inconclusive"
    a = abs(z)
    return "typical" if a < UNUSUAL_Z else "unusual" if a < ATYPICAL_Z else "atypical"


def effective_z(z: float, low_ok: bool, high_ok: bool) -> float:
    """Deviation counted towards the overall score: a deviation the pose could
    explain is not evidence of anything, so it counts as zero."""
    return z if (low_ok if z < 0 else high_ok) else 0.0


def deviation_index(z: np.ndarray) -> np.ndarray:
    """Root mean square of the three largest |z| along the last axis.

    Averaging over every ratio would let one or two clear anomalies vanish
    among many normal ratios; the largest alone would be too noisy.
    """
    a = np.sort(np.nan_to_num(np.abs(np.asarray(z, dtype=float)), nan=0.0), axis=-1)[..., -TOP_DEVIATIONS:]
    return np.sqrt((a**2).mean(axis=-1))


@dataclass
class ScoredRatio:
    value: RatioValue
    ref: RatioReference
    z: float
    status: str


@dataclass
class ProfileScore:
    profile: str
    ratios: list[ScoredRatio]
    deviation: float | None  # None if too few ratios were measurable
    percentile: float | None  # share of real photos that deviate less
    score: int | None  # 0-100, 50 = at the edge of what 95% of real photos show
    verdict: str


def score_profile(values: list[RatioValue], reference: Reference, profile: str) -> ProfileScore:
    scored = []
    for v in values:
        ref = reference.get(v.definition.id, profile, v.tier)
        if ref is None:
            continue
        z = z_score(v.value, ref)
        scored.append(ScoredRatio(v, ref, z, status_of(z, v.low_ok, v.high_ok)))

    # Ratios that cannot be judged in either direction carry no information.
    used = [s for s in scored if s.value.low_ok or s.value.high_ok]
    if len(used) < MIN_RATIOS_FOR_SCORE:
        return ProfileScore(profile, scored, None, None, None, "insufficient")

    d = float(deviation_index(np.array([effective_z(s.z, s.value.low_ok, s.value.high_ok) for s in used])))
    cal = _calibration_deviations(reference, [s.value.definition.id for s in used])
    percentile = float((cal < d).mean())
    d95 = float(np.percentile(cal, 95))
    score = int(round(100 / (1 + (d / d95) ** 3)))
    verdict = "typical" if percentile < 0.90 else "unusual" if percentile < 0.99 else "atypical"
    return ProfileScore(profile, scored, d, percentile, score, verdict)


def _calibration_deviations(reference: Reference, ratio_ids: list[str]) -> np.ndarray:
    """Deviation index of each real calibration photo over the same ratios."""
    cols = [reference.calibration_ids.index(r) for r in ratio_ids]
    z = reference.calibration_z[:, cols]
    enough = np.isfinite(z).sum(axis=1) >= max(MIN_RATIOS_FOR_SCORE, int(np.ceil(0.7 * len(cols))))
    return deviation_index(z[enough])
