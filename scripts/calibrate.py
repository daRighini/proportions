"""Build src/proportions/data/reference.json from the calibration cache.

Adult reference ranges are what the pipeline measures on real photographs of
upright, fully visible people (COCO). Children present in those photos are
removed statistically. Child profiles scale the adult centre with growth
factors from anthropometric survey data (scripts/build_anthro_tables.py).
"""

import json
from pathlib import Path

import numpy as np

from proportions.measure import measure
from proportions.pose import PersonPose
from proportions.ratios import RATIOS, compute_ratios
from proportions.reference import DATA_DIR, PROFILES
from proportions.scoring import effective_z

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "coco" / "calibration_cache.json"
MIN_TIER_SAMPLES = 80
# Children cannot be removed completely, and they sit on the low side of these
# ratios. Their low-side tolerance is therefore taken from the high side, which
# children do not reach (adult anatomy is symmetric in log space).
MIRROR_HIGH_TO_LOW = {"heads_tall", "torso_to_head"}
ADULT_CLIP_SIGMA = 2.0


def load_measurements():
    out = []
    for r in json.load(open(CACHE)):
        p = PersonPose(np.array(r["bbox"]), r["det_score"], np.array(r["wb_xy"]), np.array(r["wb_score"]),
                       np.array(r["wb_z"]), np.array(r["h26_xy"]), np.array(r["h26_score"]))
        out.append(measure(p, (r["W"], r["H"])))
    return out


def adult_mask(log_heads_tall: np.ndarray) -> np.ndarray:
    """One-sided sigma clipping: children only add a low tail to heads-tall."""
    mu = np.nanmedian(log_heads_tall)
    for _ in range(20):
        upper = log_heads_tall[log_heads_tall >= mu]
        sigma = np.percentile(upper, 68.27) - mu
        keep = log_heads_tall > mu - ADULT_CLIP_SIGMA * sigma
        new_mu = np.median(log_heads_tall[keep & (log_heads_tall < mu + ADULT_CLIP_SIGMA * sigma)])
        if abs(new_mu - mu) < 1e-5:
            break
        mu = new_mu
    return keep


def tier_stats(log_values: np.ndarray, floor: float, mirror: bool = False) -> dict:
    p = np.percentile(log_values, [2.5, 15.87, 84.13, 97.5])
    # With a clipped low tail the median is biased upwards; the upper half is not.
    mu = float(np.median(log_values))
    # Tolerance must cover both the core and the tails of the real distribution.
    high = max(p[2] - mu, (p[3] - mu) / 1.96, floor)
    low = high if mirror else max(mu - p[1], (mu - p[0]) / 1.96, floor)
    return dict(median=float(np.exp(mu)), sigma_low=float(low), sigma_high=float(high), n=int(len(log_values)))


def main():
    anthro = json.load(open(DATA_DIR / "anthro_tables.json"))["anthrokids"]
    measurements = load_measurements()
    per_person = [{rv.definition.id: rv for rv in compute_ratios(m, include_stand_ins=True)} for m in measurements]

    lht = np.array([np.log(p["heads_tall"].value) if "heads_tall" in p else np.nan for p in per_person])
    adults = adult_mask(np.where(np.isfinite(lht), lht, -np.inf))
    people = [p for p, a in zip(per_person, adults) if a]
    print(f"{len(per_person)} people measured, {len(people)} kept as adults "
          f"(heads-tall cut at {np.exp(lht[adults].min()):.2f})")

    ratios, z_columns = {}, []
    for r in RATIOS:
        table = anthro.get(r.id)
        floor = table["adult"]["sd"] / table["adult"]["median"] if table and table["adult"]["sd"] else 0.0
        tiers = {}
        samples = {t: np.log([p[r.id].value for p in people if r.id in p and p[r.id].tier == t])
                   for t in ("general", "neutral")}
        everyone = np.concatenate(list(samples.values()))
        general = samples["general"] if len(samples["general"]) >= MIN_TIER_SAMPLES else everyone
        tiers["general"] = tier_stats(general, floor, r.id in MIRROR_HIGH_TO_LOW)
        if len(samples["neutral"]) >= MIN_TIER_SAMPLES:
            tiers["neutral"] = tier_stats(samples["neutral"], floor, r.id in MIRROR_HIGH_TO_LOW)
        age_scale = {prof: (table[prof]["median"] / table["adult"]["median"] if table else 1.0) for prof in PROFILES}
        ratios[r.id] = dict(
            tiers=tiers, age_scale=age_scale,
            anthro={prof: table[prof]["median"] for prof in PROFILES} if table else None,
        )

        column = []
        for p in people:
            if r.id not in p:
                column.append(None)
                continue
            t = tiers.get(p[r.id].tier) or tiers["general"]
            v = p[r.id]
            if not (v.low_ok or v.high_ok):
                column.append(None)
                continue
            d = np.log(v.value / t["median"])
            z = float(d / (t["sigma_low"] if d < 0 else t["sigma_high"]))
            column.append(round(effective_z(z, v.low_ok, v.high_ok), 3))
        z_columns.append(column)

        line = f"{r.id:22s}"
        for t in ("neutral", "general"):
            if t in tiers:
                s = tiers[t]
                line += f" | {t}: {s['median']:.3f} -{100 * s['sigma_low']:4.1f}% +{100 * s['sigma_high']:4.1f}% (n={s['n']:3d})"
            else:
                line += " | " + " " * 39
        if table:
            line += f" | survey adult {table['adult']['median']:.3f}"
        print(line)

    out = dict(
        meta=dict(
            calibration_photos=len(per_person), calibration_adults=len(people),
            adult_heads_tall_cut=round(float(np.exp(lht[adults].min())), 3),
            source="COCO 2017 train: upright, fully visible people; pipeline measurements",
            age_scaling="AnthroKids 1977 individual records (Snyder et al., NIST)",
        ),
        ratios=ratios,
        calibration=dict(ratio_ids=[r.id for r in RATIOS], z=[list(row) for row in zip(*z_columns)]),
    )
    (DATA_DIR / "reference.json").write_text(json.dumps(out))
    print("wrote", DATA_DIR / "reference.json")


if __name__ == "__main__":
    main()
