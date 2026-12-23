"""Definitions of the body ratios that are analysed."""

from __future__ import annotations

from dataclasses import dataclass

from .measure import BodyMeasurements


@dataclass(frozen=True)
class RatioDef:
    id: str
    label: str
    group: str
    numerator: str
    denominator: str
    description: str
    # "always", "full_body" (needs stature) or "no_stature" (stand-in used only
    # when the full body is not visible).
    when: str = "always"
    low_text: str = ""
    high_text: str = ""


RATIOS: tuple[RatioDef, ...] = (
    RatioDef("heads_tall", "Height in heads", "Head", "stature", "head_height",
             "Body height divided by head height (chin to top of head).",
             "full_body", "head large for the body", "head small for the body"),
    RatioDef("torso_to_head", "Torso / head height", "Head", "torso", "head_height",
             "Shoulder-to-hip length divided by head height.",
             "no_stature", "head large or torso short", "head small or torso long"),
    RatioDef("shoulder_to_head", "Shoulder width / head height", "Head", "shoulder_width", "head_height",
             "Distance between the shoulder joints divided by head height.",
             "always", "narrow shoulders or large head", "wide shoulders or small head"),
    RatioDef("face_width_to_head", "Head width / head height", "Head", "face_width", "head_height",
             "Width of the face at ear level divided by head height.",
             "always", "head narrow or elongated", "head wide or squashed"),
    RatioDef("neck_to_head", "Neck length / head height", "Head", "neck", "head_height",
             "Distance from the chin down to the shoulder line, divided by head height.",
             "always", "short neck", "long neck"),
    RatioDef("shoulder_to_torso", "Shoulder width / torso", "Torso", "shoulder_width", "torso",
             "Distance between the shoulder joints divided by shoulder-to-hip length.",
             "always", "narrow shoulders or long torso", "wide shoulders or short torso"),
    RatioDef("hip_to_shoulder", "Hip width / shoulder width", "Torso", "hip_width", "shoulder_width",
             "Distance between the hip joints divided by distance between the shoulder joints.",
             "always", "narrow hips for the shoulders", "wide hips for the shoulders"),
    RatioDef("leg_to_stature", "Leg length / height", "Legs", "leg", "stature",
             "Hip joint to floor, measured along the leg, divided by body height.",
             "full_body", "short legs", "long legs"),
    RatioDef("thigh_to_shank", "Thigh / lower leg", "Legs", "thigh", "shank",
             "Hip-to-knee length divided by knee-to-ankle length.",
             "always", "short thigh or long lower leg", "long thigh or short lower leg"),
    RatioDef("arm_to_stature", "Arm length / height", "Arms", "arm", "stature",
             "Shoulder to wrist, measured along the arm, divided by body height.",
             "full_body", "short arms", "long arms"),
    RatioDef("arm_to_torso", "Arm length / torso", "Arms", "arm", "torso",
             "Shoulder to wrist, measured along the arm, divided by shoulder-to-hip length.",
             "no_stature", "short arms", "long arms"),
    RatioDef("upper_arm_to_forearm", "Upper arm / forearm", "Arms", "upper_arm", "forearm",
             "Shoulder-to-elbow length divided by elbow-to-wrist length.",
             "always", "short upper arm or long forearm", "long upper arm or short forearm"),
    RatioDef("hand_to_head", "Hand length / head height", "Arms", "hand", "head_height",
             "Wrist to tip of the middle finger divided by head height.",
             "always", "small hands", "large hands"),
)

RATIO_BY_ID = {r.id: r for r in RATIOS}


@dataclass
class RatioValue:
    definition: RatioDef
    value: float
    # A possibly foreshortened numerator cannot prove the ratio is too low, and
    # a possibly foreshortened denominator cannot prove it is too high.
    low_ok: bool = True
    high_ok: bool = True

    @property
    def tier(self) -> str:
        """"neutral" poses get the tight tolerance, anything else the wide one."""
        return "neutral" if self.low_ok and self.high_ok else "general"


def compute_ratios(m: BodyMeasurements, include_stand_ins: bool = False) -> list[RatioValue]:
    """Ratios that can be measured for this person.

    Stand-in ratios (used when the full body is not visible) are skipped for
    full-body subjects unless `include_stand_ins` is set, as calibration does.
    """
    has_stature = "stature" in m.lengths
    out = []
    for r in RATIOS:
        if r.when == "full_body" and not has_stature:
            continue
        if r.when == "no_stature" and has_stature and not include_stand_ins:
            continue
        num, den = m.lengths.get(r.numerator), m.lengths.get(r.denominator)
        if num is None or den is None or den.px <= 0:
            continue
        trusted = not (num.unreliable or den.unreliable)
        out.append(RatioValue(r, num.px / den.px, low_ok=trusted and not num.maybe_short,
                              high_ok=trusted and not den.maybe_short))
    return out
