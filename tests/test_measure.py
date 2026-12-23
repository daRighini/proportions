import numpy as np
import pytest

from conftest import IMAGE_SIZE
from proportions.measure import measure
from proportions.ratios import compute_ratios


def ratios_of(pose, image_size=IMAGE_SIZE):
    m = measure(pose, image_size)
    return m, {r.definition.id: r for r in compute_ratios(m)}


def test_standing_figure_is_fully_measured_in_a_neutral_pose(person_factory):
    m, r = ratios_of(person_factory())
    assert m.coverage == "full_body" and m.arms_neutral and m.legs_neutral and not m.head_cropped
    assert r["heads_tall"].value == pytest.approx(7.34, rel=0.02)
    assert r["upper_arm_to_forearm"].value == pytest.approx(184.5 / 159.5, rel=1e-3)
    # Stand-in ratios are only for subjects whose full height is not visible.
    assert "torso_to_head" not in r and "arm_to_torso" not in r
    assert all(v.low_ok and v.high_ok for k, v in r.items() if k != "neck_to_head")
    # A tucked chin can always shorten the neck, so only a long neck is conclusive.
    assert not r["neck_to_head"].low_ok and r["neck_to_head"].high_ok


def test_arms_away_from_body_can_only_be_judged_too_long(person_factory):
    m, r = ratios_of(person_factory(arm_angle_deg=60))
    assert m.arms_neutral is False and m.legs_neutral
    assert not r["arm_to_stature"].low_ok and r["arm_to_stature"].high_ok
    # Both segments may be foreshortened, so their ratio says nothing.
    assert not r["upper_arm_to_forearm"].low_ok and not r["upper_arm_to_forearm"].high_ok


def test_sitting_makes_height_and_torso_lower_bounds(person_factory):
    pose = person_factory(thigh_scale=0.4)
    for knee, hip in ((13, 11), (14, 12)):  # knees swing sideways as when sitting
        pose.h26_xy[knee, 0] += 90 * np.sign(pose.h26_xy[hip, 0] - IMAGE_SIZE[0] / 2)
    pose.wb_xy[:17] = pose.h26_xy[:17]
    m, r = ratios_of(pose)
    assert m.legs_neutral is False
    assert not r["heads_tall"].low_ok and r["heads_tall"].high_ok  # short stature proves nothing
    assert r["shoulder_to_torso"].low_ok and not r["shoulder_to_torso"].high_ok
    assert not r["thigh_to_shank"].low_ok and not r["thigh_to_shank"].high_ok
    assert not r["hip_to_shoulder"].low_ok and not r["hip_to_shoulder"].high_ok


def test_thigh_pointing_at_camera_is_detected_from_depth(person_factory):
    pose = person_factory(thigh_scale=0.5)  # still vertical in the image
    pose.wb_z[[13, 14]] += 0.5  # knees much closer to the camera than the hips
    assert measure(pose, IMAGE_SIZE).legs_neutral is False
    assert measure(person_factory(thigh_scale=0.5), IMAGE_SIZE).legs_neutral is True


def test_joints_at_the_frame_edge_are_treated_as_cut_off(person_factory):
    pose = person_factory()
    knee_y = pose.h26_xy[13, 1]
    cut = (IMAGE_SIZE[0], int(knee_y + 10))  # frame ends just below the knees
    for arr in (pose.h26_xy, pose.wb_xy):
        arr[:, 1] = np.minimum(arr[:, 1], cut[1] - 6)  # the model squeezes missing joints inside
    m, r = ratios_of(pose, cut)
    assert m.coverage == "upper_body"
    assert "thigh" not in m.lengths and "stature" not in m.lengths
    assert "torso_to_head" in r and "arm_to_torso" in r and "heads_tall" not in r


def test_head_near_top_edge_cannot_be_judged_too_small(person_factory):
    m, r = ratios_of(person_factory(top_margin=20))
    assert m.head_cropped
    assert r["heads_tall"].low_ok and not r["heads_tall"].high_ok
    assert not r["shoulder_to_head"].high_ok and not r["hand_to_head"].high_ok


def test_misplaced_chin_drops_head_ratios(person_factory):
    pose = person_factory()
    pose.wb_xy[31] = pose.h26_xy[0] + [0, 3]  # chin landed on the nose
    m, r = ratios_of(pose)
    assert "head_height" not in m.lengths and "heads_tall" not in r
    assert "leg_to_stature" in r
