"""Compute anthropometric ratio statistics by age band from raw survey data.

Sources (download into .cache/anthro/, see README):
  * AnthroKids 1977 individual records (Snyder et al., via NIST)
  * ANSUR II public male/female files (used only as an adult cross-check)

Writes src/proportions/data/anthro_tables.json. The pipeline does not use these
absolute values as thresholds: pose keypoints are not anthropometric landmarks.
They supply how each ratio *scales with age* relative to young adults.
"""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / ".cache" / "anthro"
OUT = ROOT / "src" / "proportions" / "data" / "anthro_tables.json"

BANDS = {
    "age_2_3": (2, 4),
    "age_4_5": (4, 6),
    "age_6_8": (6, 9),
    "age_9_11": (9, 12),
    "age_12_14": (12, 15),
    "age_15_17": (15, 18),
    "adult": (17, 21),  # oldest AnthroKids subjects: the young-adult anchor
}


def load_anthrokids():
    rows = list(csv.reader(open(SRC / "anthrokids.csv", encoding="latin-1")))
    header = [h.strip() for h in rows[0]]
    col = {}
    for i, h in enumerate(header):
        col.setdefault(h, i)
    data = rows[2:]  # row 1 holds column types

    def arr(name):
        a = np.array([float(r[col[name]] or 0) for r in data])
        a[a <= 0] = np.nan  # zero encodes "not measured"
        return a

    return arr, arr("AGE IN YEARS") / 1000.0, np.array([r[col["SEX"]] for r in data])


def anthrokids_ratios(arr):
    st, head = arr("STATURE"), arr("HEAD HEIGHT")
    biac, ar, rs = arr("BIOCROMIAL BREADTH"), arr("ACROMION-RADIALE LENGTH"), arr("RADIALE-STYLION LENGTH")
    supra, troch, tib, sph = (arr("SUPRASTERNALE HEIGHT"), arr("TROCHANTERIC HEIGHT"),
                              arr("TIBIALE HEIGHT"), arr("SPHYRION HEIGHT"))
    # Hip joint centre separation from inter-ASIS distance (Hara et al. 2016).
    hjc = 2 * (10 + 0.329 * arr("BISPINOUS BREADTH"))
    torso = supra - troch
    return {
        "heads_tall": st / head,
        "face_width_to_head": arr("BIZYGOMATIC BREADTH") / head,
        "_above_suprasternale_to_stature": (st - supra) / st,
        "shoulder_to_stature": biac / st,
        "shoulder_to_torso": biac / torso,
        "_hand_to_stature": arr("HAND LENGTH") / st,
        "hip_to_shoulder": hjc / biac,
        "torso_to_stature": torso / st,
        "leg_to_stature": troch / st,
        "thigh_to_shank": (troch - tib) / (tib - sph),
        "arm_to_stature": (ar + rs) / st,
        "upper_arm_to_forearm": ar / rs,
        "hand_to_forearm": arr("HAND LENGTH") / rs,
        "arm_to_torso": (ar + rs) / torso,
    }


def band_stats(values, age, sex, lo, hi):
    """Sex-balanced median and SD: average of the per-sex statistics."""
    meds, sds, n = [], [], 0
    for s in ("1", "2"):
        v = values[(age >= lo) & (age < hi) & (sex == s) & np.isfinite(values)]
        if len(v) < 8:
            continue
        meds.append(np.median(v))
        sds.append(np.std(v, ddof=1))
        n += len(v)
    if not meds:
        return None
    # Pooled SD includes the between-sex difference in medians.
    between = np.var(meds) if len(meds) > 1 else 0.0
    return dict(median=float(np.mean(meds)), sd=float(np.sqrt(np.mean(np.square(sds)) + between)), n=n)


def ansur_check():
    out = {}
    cols = {}
    for name in ("ansur_male.csv", "ansur_female.csv"):
        rows = list(csv.DictReader(open(SRC / name, encoding="latin-1")))
        for k in ("stature", "biacromialbreadth", "trochanterionheight", "acromionradialelength",
                  "radialestylionlength", "handlength", "tibialheight", "suprasternaleheight", "span",
                  "lateralmalleolusheight", "bizygomaticbreadth"):
            cols.setdefault(name, {})[k] = np.array([float(r[k]) for r in rows])
    per_sex = []
    for c in cols.values():
        per_sex.append({
            "shoulder_to_stature": c["biacromialbreadth"] / c["stature"],
            "leg_to_stature": c["trochanterionheight"] / c["stature"],
            "torso_to_stature": (c["suprasternaleheight"] - c["trochanterionheight"]) / c["stature"],
            "arm_to_stature": (c["acromionradialelength"] + c["radialestylionlength"]) / c["stature"],
            "upper_arm_to_forearm": c["acromionradialelength"] / c["radialestylionlength"],
            "hand_to_forearm": c["handlength"] / c["radialestylionlength"],
            "thigh_to_shank": (c["trochanterionheight"] - c["tibialheight"])
            / (c["tibialheight"] - c["lateralmalleolusheight"]),
            "span_to_stature": c["span"] / c["stature"],
        })
    for k in per_sex[0]:
        meds = [np.median(p[k]) for p in per_sex]
        sds = [np.std(p[k], ddof=1) for p in per_sex]
        out[k] = dict(median=float(np.mean(meds)), sd=float(np.sqrt(np.mean(np.square(sds)) + np.var(meds))),
                      male_median=float(meds[0]), female_median=float(meds[1]))
    return out


def main():
    arr, age, sex = load_anthrokids()
    ratios = anthrokids_ratios(arr)
    tables = {}
    for rid, values in ratios.items():
        tables[rid] = {band: band_stats(values, age, sex, lo, hi) for band, (lo, hi) in BANDS.items()}
    # Head and body dimensions were taken on different children, so ratios mixing
    # the two are derived from stature-normalised band medians (no SD available).
    def derive(fn):
        return {b: dict(median=float(fn(b)), sd=None, n=0, derived=True) for b in BANDS}

    med = lambda rid, b: tables[rid][b]["median"]  # noqa: E731
    tables["shoulder_to_head"] = derive(lambda b: med("shoulder_to_stature", b) * med("heads_tall", b))
    tables["torso_to_head"] = derive(lambda b: med("torso_to_stature", b) * med("heads_tall", b))
    tables["neck_to_head"] = derive(
        lambda b: med("_above_suprasternale_to_stature", b) * med("heads_tall", b) - 1)
    tables["hand_to_head"] = derive(lambda b: med("_hand_to_stature", b) * med("heads_tall", b))
    del tables["_above_suprasternale_to_stature"], tables["_hand_to_stature"]
    ansur = ansur_check()

    print(f"{'ratio':22s}" + "".join(f"{b:>11s}" for b in BANDS) + "   ANSUR adult")
    for rid, t in tables.items():
        line = f"{rid:22s}" + "".join(f"{t[b]['median']:11.3f}" if t[b] else f"{'-':>11s}" for b in BANDS)
        if rid in ansur:
            line += f"   {ansur[rid]['median']:.3f} (M {ansur[rid]['male_median']:.3f} / F {ansur[rid]['female_median']:.3f})"
        print(line)
    print("relative SD (sd/median):")
    for rid, t in tables.items():
        if t["adult"]["sd"] is not None:
            print(f"{rid:22s}" + "".join(f"{t[b]['sd'] / t[b]['median']:11.3f}" for b in BANDS))
    print("n per band (heads_tall):", {b: tables["heads_tall"][b]["n"] for b in BANDS})
    print(f"ANSUR span/stature: {ansur['span_to_stature']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(
        dict(
            sources=dict(
                anthrokids="Snyder et al. 1977, Anthropometry of Infants, Children and Youths to Age 18 "
                "for Product Safety Design; individual records republished by NIST (AnthroKids)",
                ansur="ANSUR II (2012) US Army Anthropometric Survey, public release",
                hip_joint_centre="Hara et al. 2016, hip joint centre from inter-ASIS distance",
            ),
            bands={b: list(r) for b, r in BANDS.items()},
            anthrokids=tables,
            ansur_adult=ansur,
        ),
        open(OUT, "w"), indent=1,
    )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
