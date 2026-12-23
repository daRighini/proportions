import numpy as np
import pytest

from conftest import IMAGE_SIZE
from proportions.measure import measure
from proportions.ratios import RATIO_BY_ID, RatioValue, compute_ratios
from proportions.reference import PROFILES, RatioReference, load_reference
from proportions.scoring import deviation_index, effective_z, score_profile, status_of, z_score


def score(pose, profile="adult"):
    return score_profile(compute_ratios(measure(pose, IMAGE_SIZE)), load_reference(), profile)


def by_id(ps):
    return {s.value.definition.id: s for s in ps.ratios}


def test_z_score_uses_the_tolerance_of_the_deviation_direction():
    ref = RatioReference(median=1.0, sigma_low=0.2, sigma_high=0.05)
    assert z_score(np.exp(0.1), ref) == pytest.approx(2.0)
    assert z_score(np.exp(-0.1), ref) == pytest.approx(-0.5)


def test_deviation_the_pose_could_explain_is_inconclusive_and_not_counted():
    assert status_of(-3.5) == "atypical" and status_of(2.4) == "unusual" and status_of(1.9) == "typical"
    assert status_of(-3.5, low_ok=False) == "inconclusive"
    assert status_of(3.5, low_ok=False) == "atypical"
    assert status_of(-1.0, low_ok=False) == "typical"
    assert status_of(0.3, low_ok=False, high_ok=False) == "inconclusive"  # cannot be judged at all
    assert effective_z(-3.5, low_ok=False, high_ok=True) == 0.0
    assert effective_z(3.5, low_ok=False, high_ok=True) == 3.5


def test_deviation_index_is_driven_by_the_three_largest_deviations():
    one_big = np.array([4.0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert deviation_index(one_big) == pytest.approx(4 / np.sqrt(3))
    assert deviation_index(np.r_[one_big, np.zeros(20)]) == deviation_index(one_big)  # no dilution
    assert deviation_index(np.array([np.nan, -3.0, 3.0, 3.0])) == pytest.approx(3.0)


def test_typical_figure_scores_as_typical(person_factory):
    ps = score(person_factory())
    assert ps.verdict == "typical" and ps.score >= 85
    assert all(s.status == "typical" for s in ps.ratios)


@pytest.mark.parametrize(
    "kwargs, ratio, sign",
    [(dict(arm=1.35), "arm_to_stature", 1), (dict(head=0.6), "heads_tall", 1), (dict(head=1.6), "heads_tall", -1),
     (dict(leg=1.7), "leg_to_stature", 1)],
)
def test_gross_distortions_are_flagged_on_the_right_ratio(person_factory, kwargs, ratio, sign):
    ps = score(person_factory(**kwargs))
    target = by_id(ps)[ratio]
    assert target.status in ("unusual", "atypical") and np.sign(target.z) == sign
    assert ps.verdict in ("unusual", "atypical") and ps.score < score(person_factory()).score


def test_short_looking_raised_arms_are_not_flagged_but_long_ones_are(person_factory):
    short = by_id(score(person_factory(arm=0.5, arm_angle_deg=60)))["arm_to_stature"]
    assert short.z < -3 and short.status == "inconclusive"
    long = by_id(score(person_factory(arm=1.5, arm_angle_deg=60)))["arm_to_stature"]
    assert long.status in ("unusual", "atypical")


def test_child_proportions_fit_a_child_profile_better_than_adult():
    ref = load_reference()
    # Values at the centre of the 4-5 year reference.
    values = [RatioValue(RATIO_BY_ID[r], ref.get(r, "age_4_5", "neutral").median)
              for r in ("heads_tall", "shoulder_to_head", "leg_to_stature", "arm_to_stature", "hip_to_shoulder")]
    scores = {p: score_profile(values, ref, p) for p in PROFILES}
    assert min(scores, key=lambda p: scores[p].deviation) == "age_4_5"
    assert scores["age_4_5"].verdict == "typical" and scores["adult"].verdict != "typical"
    assert by_id(scores["adult"])["heads_tall"].z < -2  # large head for an adult


def test_too_few_conclusive_ratios_gives_no_score():
    ref = load_reference()
    values = [RatioValue(RATIO_BY_ID["heads_tall"], 7.3), RatioValue(RATIO_BY_ID["leg_to_stature"], 0.5),
              RatioValue(RATIO_BY_ID["thigh_to_shank"], 1.0, low_ok=False, high_ok=False)]
    ps = score_profile(values, ref, "adult")
    assert ps.score is None and ps.verdict == "insufficient"
