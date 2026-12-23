"""Reference ranges for each ratio, per age profile and pose tier.

`data/reference.json` is produced by `scripts/calibrate.py`. Adult values are
calibrated on what this pipeline measures on real photographs; child profiles
scale the adult centre by growth factors from anthropometric survey data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parent / "data"

# id -> (label, description), youngest last so the default comes first.
PROFILES: dict[str, tuple[str, str]] = {
    "adult": ("Adult", "18 years and older"),
    "age_15_17": ("Teen 15-17", "15 to 17 years"),
    "age_12_14": ("Child 12-14", "12 to 14 years"),
    "age_9_11": ("Child 9-11", "9 to 11 years"),
    "age_6_8": ("Child 6-8", "6 to 8 years"),
    "age_4_5": ("Child 4-5", "4 to 5 years"),
    "age_2_3": ("Child 2-3", "2 to 3 years"),
}
DEFAULT_PROFILE = "adult"


@dataclass(frozen=True)
class RatioReference:
    median: float
    sigma_low: float  # log-space tolerance for values below the median
    sigma_high: float  # log-space tolerance for values above the median

    @property
    def typical_range(self) -> tuple[float, float]:
        """Range containing roughly 95% of real photos."""
        return (float(self.median * np.exp(-2 * self.sigma_low)), float(self.median * np.exp(2 * self.sigma_high)))


class Reference:
    def __init__(self, raw: dict):
        self.meta = raw["meta"]
        self._ratios = raw["ratios"]
        self.calibration_ids: list[str] = raw["calibration"]["ratio_ids"]
        self.calibration_z = np.array(raw["calibration"]["z"], dtype=float)  # nan where not measured

    def get(self, ratio_id: str, profile: str, tier: str) -> RatioReference | None:
        entry = self._ratios.get(ratio_id)
        if entry is None:
            return None
        t = entry["tiers"].get(tier) or entry["tiers"]["general"]
        scale = entry["age_scale"].get(profile, 1.0)
        return RatioReference(t["median"] * scale, t["sigma_low"], t["sigma_high"])

    def anthropometric(self, ratio_id: str, profile: str) -> float | None:
        """Value from anthropometric surveys, for context only."""
        return (self._ratios.get(ratio_id, {}).get("anthro") or {}).get(profile)


@lru_cache(maxsize=1)
def load_reference() -> Reference:
    return Reference(json.loads((DATA_DIR / "reference.json").read_text()))
