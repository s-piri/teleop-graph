import itertools
import math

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


def test_acceleration_never_exceeds_the_limit_before_arrival(lim):
    lim.reset([0.0])
    cmds = [0.0] + run(lim, 0.9, 1000)
    vel = [(b - a) / DT for a, b in itertools.pairwise(cmds)]
    first_arrival = cmds.index(0.9)
    assert first_arrival > 10
    # vel[k] is the step that produced cmds[k + 1]; the arrival step is excluded.
    for k in range(1, first_arrival - 1):
        assert abs(vel[k] - vel[k - 1]) <= 1.5 * DT + 1e-9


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


@pytest.mark.parametrize("dt", [0.0, -0.1])
def test_zero_or_negative_dt_does_not_move(lim, dt):
    lim.reset([0.0])
    run(lim, 0.9, 50)
    before = lim.command
    assert lim.step([0.9], dt) == before
    assert lim.command == before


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
