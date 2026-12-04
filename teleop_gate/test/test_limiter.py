import itertools
import math
import random

import pytest
from teleop_gate.limiter import MAX_DT_S, JointLimiter

DT = 0.005


@pytest.fixture
def lim():
    return JointLimiter([-1.0], [1.0], [0.3], [1.5])


def run(lim, target, ticks, dt=DT):
    return [lim.step([target], dt)[0] for _ in range(ticks)]


def test_reset_sets_the_command_exactly(lim):
    lim.reset([0.25])
    assert lim.command == (0.25,)


def test_speed_never_exceeds_the_limit(lim):
    lim.reset([0.0])
    cmds = [0.0] + run(lim, 0.9, 1000)
    assert max(abs(b - a) for a, b in itertools.pairwise(cmds)) <= 0.3 * DT + 1e-12


def test_acceleration_never_exceeds_the_limit_on_any_tick(lim):
    lim.reset([0.0])
    cmds = [0.0] + run(lim, 0.9, 1000)
    assert cmds.index(0.9) > 10
    vel = [0.0] + [(b - a) / DT for a, b in itertools.pairwise(cmds)]
    assert all(abs(b - a) <= 1.5 * DT + 1e-9 for a, b in itertools.pairwise(vel))


def test_never_overshoots_and_arrives(lim):
    lim.reset([0.0])
    cmds = run(lim, 0.9, 1000)
    assert all(c <= 0.9 for c in cmds)
    assert cmds == sorted(cmds)
    assert cmds[-1] == 0.9


def test_a_late_tick_is_capped(lim):
    lim.reset([0.0])
    run(lim, 0.9, 200)
    before = lim.command[0]
    after = lim.step([0.9], 0.5)[0]
    assert 0.0 < after - before <= 0.3 * MAX_DT_S + 1e-12


def make():
    return JointLimiter([-1.0], [1.0], [0.3], [1.5])


@pytest.mark.parametrize("dt", [0.0, -0.1])
def test_zero_or_negative_dt_does_not_move(lim, dt):
    lim.reset([0.0])
    run(lim, 0.9, 50)
    before = lim.command
    assert lim.step([0.9], dt) == before
    assert lim.command == before
    twin = make()
    twin.reset([0.0])
    run(twin, 0.9, 50)
    assert lim.step([0.9], DT) == twin.step([0.9], DT)  # velocity was untouched


def test_motion_past_a_limit_is_refused(lim):
    lim.reset([0.9])
    assert run(lim, 5.0, 2000)[-1] == 1.0


def test_starting_outside_a_limit_is_not_pulled_inward(lim):
    lim.reset([1.2])
    assert run(lim, 1.5, 400)[-1] == 1.2
    lim.reset([1.2])
    assert run(lim, 1.2, 400)[-1] == 1.2


def test_starting_outside_a_limit_may_move_inward(lim):
    lim.reset([1.2])
    assert run(lim, 0.5, 4000)[-1] == 0.5


@pytest.mark.parametrize("bad", [[0.1, 0.2], [], [math.nan], [math.inf], [-math.inf]])
def test_wrong_length_or_non_finite_target_is_an_error(lim, bad):
    lim.reset([0.0])
    run(lim, 0.9, 50)
    before = lim.command
    with pytest.raises(ValueError):
        lim.step(bad, DT)
    assert lim.command == before
    # velocity untouched too: the next step continues as if the bad call never happened
    twin = JointLimiter([-1.0], [1.0], [0.3], [1.5])
    twin.reset([0.0])
    run(twin, 0.9, 50)
    assert lim.step([0.9], DT) == twin.step([0.9], DT)


def test_construction_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        JointLimiter([-1.0], [1.0, 2.0], [0.3], [1.5])


def test_reset_rejects_wrong_length(lim):
    with pytest.raises(ValueError):
        lim.reset([0.0, 0.0])


def test_two_joints_are_independent():
    lim = JointLimiter([-1.0, -1.0], [1.0, 1.0], [0.3, 0.1], [1.5, 1.5])
    lim.reset([0.0, 0.0])
    for _ in range(3000):
        out = lim.step([0.5, 0.5], DT)
    assert out == (0.5, 0.5)


def velocities(cmds, start):
    return [(b - a) / DT for a, b in itertools.pairwise([start] + cmds)]


def assert_accel_ok(cmds, start):
    vel = [0.0] + velocities(cmds, start)
    assert all(abs(b - a) <= 1.5 * DT + 1e-9 for a, b in itertools.pairwise(vel))


def test_random_targets_respect_speed_acceleration_and_limits(lim):
    rng = random.Random(1234)
    lim.reset([0.0])
    prev, prev_v = 0.0, 0.0
    target, hold = 0.0, 0
    for _ in range(20000):
        if hold == 0:
            target, hold = rng.uniform(-3.0, 3.0), rng.randint(1, 40)
        hold -= 1
        cmd = lim.step([target], DT)[0]
        v = (cmd - prev) / DT
        assert -1.0 <= cmd <= 1.0
        assert abs(cmd - prev) <= 0.3 * DT + 1e-12
        assert abs(v - prev_v) <= 1.5 * DT + 1e-9
        prev, prev_v = cmd, v


def test_mixed_tick_lengths_never_pass_a_joint_limit(lim):
    rng = random.Random(1234)
    lim.reset([0.0])
    target, hold = 0.0, 0
    for _ in range(20000):
        if hold == 0:
            target, hold = rng.uniform(-3.0, 3.0), rng.randint(1, 40)
        hold -= 1
        cmd = lim.step([target], rng.choice([0.001, 0.005, 0.02, 0.2]))[0]
        assert -1.0 <= cmd <= 1.0


@pytest.mark.parametrize("bad_dt", [math.nan, math.inf])
def test_non_finite_dt_is_an_error_and_changes_nothing(lim, bad_dt):
    lim.reset([0.0])
    run(lim, 0.9, 100)
    twin = make()
    twin.reset([0.0])
    run(twin, 0.9, 100)
    with pytest.raises(ValueError):
        lim.step([0.9], bad_dt)
    assert lim.command == twin.command
    assert lim.step([0.9], DT) == twin.step([0.9], DT)


def test_a_bad_target_leaves_every_joint_unchanged():
    def two():
        j = JointLimiter([-1.0, -1.0], [1.0, 1.0], [0.3, 0.3], [1.5, 1.5])
        j.reset([0.0, 0.0])
        for _ in range(50):
            j.step([0.9, 0.9], DT)
        return j

    lim, twin = two(), two()
    with pytest.raises(ValueError):
        lim.step([0.5, math.nan], DT)
    assert lim.command == twin.command
    assert lim.step([0.9, 0.9], DT) == twin.step([0.9, 0.9], DT)
