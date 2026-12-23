"""tests/fixtures/parity.json is what the browser implementation is tested
against (tests/js/parity.test.js), so it must match what this package computes."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_parity_fixture as fixture_builder  # noqa: E402

from proportions.web import web_spec  # noqa: E402

REBUILD = "run `uv run python scripts/build_parity_fixture.py`, then `node --test tests/js/`"


@pytest.fixture(scope="module")
def fixture():
    return json.loads(fixture_builder.FIXTURE.read_text())


def assert_same(actual, expected, path="fixture"):
    """Equal up to floating-point noise, which may differ between machines."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), f"{path}: keys differ. {REBUILD}"
        for key in expected:
            assert_same(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), f"{path}: length differs. {REBUILD}"
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_same(a, e, f"{path}[{i}]")
    elif isinstance(expected, float) or isinstance(actual, float):
        assert actual == pytest.approx(expected, rel=1e-6, abs=1e-6), f"{path}: {actual} != {expected}. {REBUILD}"
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}. {REBUILD}"


def current(value):
    return json.loads(json.dumps(value))


def test_shared_constants_are_current(fixture):
    assert_same(current(web_spec()), fixture["spec"], "spec")


def test_expected_people_are_current(fixture):
    for case in fixture["cases"]:
        assert_same(current(fixture_builder.expected_person(case)), case["expected"], case["name"])


def test_expected_comparison_is_current(fixture):
    assert_same(current(fixture_builder.expected_compare(fixture["cases"])), fixture["compare"], "compare")


def test_expected_image_steps_are_current(fixture):
    assert_same(current(fixture_builder.vision_cases()), fixture["vision"], "vision")
