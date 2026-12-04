import math

import pytest
from teleop_fakes.scripts import Sample, from_spec

BASE = (0.0, 0.1, 0.2)


def test_hold_returns_the_base_pose():
    f = from_spec({"kind": "hold"}, BASE)
    assert f(0.0).positions == pytest.approx(BASE)
    assert f(100.0).positions == pytest.approx(BASE)
    assert isinstance(f(0.0), Sample)


def test_negative_time_behaves_like_zero():
    f = from_spec({"kind": "sine", "joint": 1, "amplitude": 0.2, "frequency_hz": 0.25}, BASE)
    assert f(-5.0) == f(0.0)


def test_sine_moves_one_joint_about_the_base():
    f = from_spec({"kind": "sine", "joint": 1, "amplitude": 0.2, "frequency_hz": 0.25}, BASE)
    assert f(1.0).positions == pytest.approx((0.0, 0.3, 0.2))
    assert f(2.0).positions == pytest.approx(BASE, abs=1e-12)
    assert f(3.0).positions == pytest.approx((0.0, -0.1, 0.2))


def test_step_changes_at_the_given_time():
    f = from_spec({"kind": "step", "joint": 2, "size": 0.4, "at_s": 2.0}, BASE)
    assert f(1.99).positions == pytest.approx(BASE)
    assert f(2.0).positions == pytest.approx((0.0, 0.1, 0.6))
    assert f(50.0).positions == pytest.approx((0.0, 0.1, 0.6))


def test_deadman_is_released_first_then_pressed():
    f = from_spec({"kind": "hold"}, BASE)
    assert not f(0.5).deadman
    assert f(1.0).deadman


def test_press_time_is_configurable():
    f = from_spec({"kind": "hold", "press_at_s": 2}, BASE)
    assert not f(1.9).deadman
    assert f(2.0).deadman


def test_deadman_release_time():
    f = from_spec({"kind": "hold", "release_at_s": 3.0}, BASE)
    assert f(2.9).deadman
    assert not f(3.0).deadman


def test_json_ints_and_lists_are_accepted_and_base_is_copied():
    base = [0, 1, 2]
    f = from_spec({"kind": "step", "joint": 0, "size": 1, "at_s": 0}, base)
    base[0] = 99
    assert f(0.0).positions == (1.0, 1.0, 2.0)
    assert all(isinstance(v, float) for v in f(0.0).positions)


@pytest.mark.parametrize(
    "spec",
    [
        {"kind": "wobble"},
        {},
        {"kind": "sine", "joint": 3, "amplitude": 0.1, "frequency_hz": 1.0},
        {"kind": "sine", "joint": -1, "amplitude": 0.1, "frequency_hz": 1.0},
        {"kind": "sine", "joint": 1.0, "amplitude": 0.1, "frequency_hz": 1.0},
        {"kind": "sine", "joint": True, "amplitude": 0.1, "frequency_hz": 1.0},
        {"kind": "sine", "joint": 1, "amplitude": 0.1},
        {"kind": "sine", "joint": 1, "amplitude": 0.1, "frequency_hz": -1.0},
        {"kind": "sine", "joint": 1, "amplitude": math.nan, "frequency_hz": 1.0},
        {"kind": "step", "joint": 5, "size": 0.1, "at_s": 1.0},
        {"kind": "step", "joint": 1, "size": 0.1},
        {"kind": "step", "joint": 1, "size": math.inf, "at_s": 1.0},
        {"kind": "hold", "release_at_s": 1.0},
        {"kind": "hold", "release_at_s": 0.5},
        {"kind": "hold", "press_at_s": math.nan},
        {"kind": "hold", "frequency_hz": 1.0},
        {"kind": "hold", "colour": "red"},
    ],
)
def test_bad_specs_are_errors(spec):
    with pytest.raises(ValueError):
        from_spec(spec, BASE)


def test_error_names_the_offending_key():
    with pytest.raises(ValueError, match="frequency_hz"):
        from_spec({"kind": "sine", "joint": 1, "amplitude": 0.1}, BASE)
    with pytest.raises(ValueError, match="colour"):
        from_spec({"kind": "hold", "colour": "red"}, BASE)
    with pytest.raises(ValueError, match="joint"):
        from_spec({"kind": "step", "joint": 9, "size": 1, "at_s": 0}, BASE)
    with pytest.raises(ValueError, match="kind"):
        from_spec({"kind": "wobble"}, BASE)
