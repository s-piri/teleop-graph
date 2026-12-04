import math

import pytest
from teleop_fakes.arm_model import LaggingArm


def test_moves_63_percent_of_the_way_in_one_time_constant():
    arm = LaggingArm([0.0], time_constant_s=0.08)
    for _ in range(80):
        arm.step([1.0], 0.001)
    assert arm.positions[0] == pytest.approx(1 - math.exp(-1), abs=1e-3)


def test_a_stalled_joint_does_not_move():
    arm = LaggingArm([0.0, 0.0], stalled=[1])
    for _ in range(1000):
        arm.step([1.0, 1.0], 0.005)
    assert arm.positions[0] == pytest.approx(1.0, abs=1e-6)
    assert arm.positions[1] == 0.0


def test_no_command_means_no_motion():
    arm = LaggingArm([0.3])
    arm.step(None, 0.005)
    assert arm.positions == (0.3,)


@pytest.mark.parametrize("dt", [0.0, -1.0])
def test_zero_or_negative_dt_changes_nothing(dt):
    arm = LaggingArm([0.3])
    assert arm.step([1.0], dt) == (0.3,)
    assert arm.positions == (0.3,)


def test_wrong_length_command_is_an_error():
    arm = LaggingArm([0.0, 0.0])
    with pytest.raises(ValueError):
        arm.step([1.0], 0.005)


def test_an_own_speed_limit_caps_each_joint_toward_its_command():
    arm = LaggingArm([0.0, 0.0], max_speed=0.15)
    previous = arm.positions
    for _ in range(200):  # 1 s
        now = arm.step([1.0, -1.0], 0.005)
        assert all(abs(b - a) <= 0.15 * 0.005 + 1e-12 for a, b in zip(previous, now))
        previous = now
    assert arm.positions == pytest.approx((0.15, -0.15), abs=1e-9)


def test_near_its_command_a_speed_limited_arm_still_lags_first_order():
    limited, free = LaggingArm([0.0], max_speed=0.15), LaggingArm([0.0])
    for _ in range(100):
        assert limited.step([0.001], 0.005) == free.step([0.001], 0.005)


def test_without_an_own_speed_limit_the_arm_is_unchanged():
    arm, twin = LaggingArm([0.0], max_speed=None), LaggingArm([0.0])
    for _ in range(100):
        assert arm.step([1.0], 0.005) == twin.step([1.0], 0.005)


@pytest.mark.parametrize("max_speed", [0.0, -0.1, math.nan])
def test_an_own_speed_limit_must_be_positive(max_speed):
    with pytest.raises(ValueError):
        LaggingArm([0.0], max_speed=max_speed)
