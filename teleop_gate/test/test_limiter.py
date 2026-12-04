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


def make():
    return JointLimiter([-1.0], [1.0], [0.3], [1.5])


def test_a_late_tick_is_capped(lim):
    lim.reset([0.0])
    run(lim, 0.9, 200)
    twin = make()
    twin.reset([0.0])
    run(twin, 0.9, 200)
    before = lim.command[0]
    after = lim.step([0.9], 0.5)[0]
    assert 0.0 < after - before <= 0.3 * MAX_DT_S + 1e-12
    assert after == run(twin, 0.9, round(MAX_DT_S / DT))[-1]  # MAX_DT_S in whole pieces


@pytest.mark.parametrize("dt", [0.0, -0.1])
def test_zero_or_negative_dt_does_not_move(lim, dt):
    lim.reset([0.0])
    run(lim, 0.9, 50)
    lim.step([0.9], 0.007)  # leaves time over for the next tick
    before = lim.command
    assert lim.step([0.9], dt) == before
    assert lim.command == before
    twin = make()
    twin.reset([0.0])
    run(twin, 0.9, 50)
    twin.step([0.9], 0.007)
    # velocity and the time carried over were untouched
    assert run(lim, 0.9, 20, dt=0.004) == run(twin, 0.9, 20, dt=0.004)


SIDES = pytest.mark.parametrize("side", [1.0, -1.0], ids=["upper", "lower"])


@SIDES
def test_motion_past_a_limit_is_refused(lim, side):
    lim.reset([0.9 * side])
    assert run(lim, 5.0 * side, 2000)[-1] == 1.0 * side


@SIDES
def test_starting_outside_a_limit_is_not_pulled_inward(lim, side):
    lim.reset([1.2 * side])
    assert run(lim, 1.5 * side, 400)[-1] == 1.2 * side
    lim.reset([1.2 * side])
    assert run(lim, 1.2 * side, 400)[-1] == 1.2 * side


@SIDES
def test_starting_outside_a_limit_may_move_inward(lim, side):
    lim.reset([1.2 * side])
    assert run(lim, 0.5 * side, 4000)[-1] == 0.5 * side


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
    lim = JointLimiter([-1.0, -1.0], [1.0, 1.0], [0.3, 0.1], [1.5, 0.7])
    alone = [JointLimiter([-1.0], [1.0], [0.3], [1.5]), JointLimiter([-1.0], [1.0], [0.1], [0.7])]
    lim.reset([0.0, 0.0])
    for twin in alone:
        twin.reset([0.0])
    targets = (0.5, -0.7)
    for _ in range(3000):
        out = lim.step(targets, DT)
        assert out == tuple(twin.step([t], DT)[0] for twin, t in zip(alone, targets))
    assert out == targets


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


# Landing exactly on the target moves the command by less than v*dt, so the velocity seen in
# command differences can drop a little more on that tick (and rebound on the next): allow double.
def assert_accel_ok(cmds, target_after, start=0.0):
    """target_after maps tick index to the target in force on that tick."""
    prev, prev_v = start, 0.0
    allowed_double = -1
    for k, cmd in enumerate(cmds):
        v = (cmd - prev) / DT
        landing = cmd == target_after[k] and prev != target_after[k]
        if landing:
            allowed_double = k + 1
        limit = 1.5 * DT * (2 if k <= allowed_double else 1) + 1e-9
        assert abs(v - prev_v) <= limit, (k, v, prev_v)
        prev, prev_v = cmd, v


def test_a_target_reversal_brakes_within_the_acceleration_limit(lim):
    lim.reset([0.0])
    first = run(lim, 0.9, 200)
    new_target = lim.command[0] - 0.001
    second = run(lim, new_target, 600)
    assert_accel_ok(first + second, [0.9] * 200 + [new_target] * 600)
    assert max(second) - new_target <= 0.3**2 / (2 * 1.5) + 0.002
    assert second[-1] == new_target


def test_a_target_set_to_the_command_while_cruising_brakes_smoothly(lim):
    lim.reset([0.0])
    first = run(lim, 0.9, 200)
    new_target = lim.command[0]
    second = run(lim, new_target, 600)
    assert_accel_ok(first + second, [0.9] * 200 + [new_target] * 600)
    assert second[-1] == new_target


# The limiter moves in whole pieces of its nominal period (DT here) and carries the time
# left over to the next tick, so uneven ticks can delay the command but cannot bend it.


@pytest.mark.parametrize("period_s", [0.0, -DT, math.nan, math.inf])
def test_the_period_must_be_positive_and_finite(period_s):
    with pytest.raises(ValueError):
        JointLimiter([-1.0], [1.0], [0.3], [1.5], period_s=period_s)


def test_ticks_up_to_1_ms_off_their_5_ms_slots_give_the_same_commands():
    # A timer fires each tick up to 1 ms early or late against its own 5 ms schedule.
    rng = random.Random(7)
    times = [k * DT + rng.uniform(-0.001, 0.001) for k in range(1200)]
    targets = [0.9 if k < 300 else -0.4 if k < 700 else 0.2 for k in range(len(times))]
    lim, twin = make(), make()
    lim.reset([0.0])
    twin.reset([0.0])
    for previous, now, target in zip(times, times[1:], targets):
        assert lim.step([target], now - previous) == twin.step([target], DT)
    assert lim.command == (0.2,)


def sometimes_late(late_s, share):
    def tick_length(rng):
        return late_s if rng.random() < share else rng.uniform(0.004, 0.006)

    return tick_length


@pytest.mark.parametrize("limits", [(0.3, 1.5), (1.0, 5.0), (2.0, 10.0)])
@pytest.mark.parametrize(
    "tick_length",
    [sometimes_late(0.015, 0.02), sometimes_late(0.040, 0.01)],
    ids=["2% at 15 ms", "1% at 40 ms"],
)
def test_uneven_ticks_never_carry_the_command_past_a_stationary_goal(limits, tick_length):
    speed, accel = limits
    for seed in range(50):
        rng = random.Random(seed)
        lim = JointLimiter([-3.0], [3.0], [speed], [accel])
        lim.reset([0.0])
        goal = rng.uniform(0.05, 0.9)
        cmds = [0.0] + [lim.step([goal], tick_length(rng))[0] for _ in range(1500)]
        assert all(c <= goal + 1e-12 for c in cmds), seed
        assert all(b >= a for a, b in itertools.pairwise(cmds)), seed  # never reverses
        assert cmds[-1] == goal


@pytest.mark.parametrize("tick_s", [0.004, 0.007])
def test_steady_ticks_off_the_nominal_period_run_pieces_at_the_nominal_rate(tick_s):
    def far():  # a goal so far away that the command is still moving after 10 s
        lim = JointLimiter([-10.0], [10.0], [0.3], [1.5])
        lim.reset([0.0])
        return lim

    lim, nominal = far(), far()
    ticks = round(10.0 / tick_s)
    for _ in range(ticks):
        command = lim.step([9.0], tick_s)[0]
    after_each_piece = [nominal.step([9.0], DT)[0] for _ in range(2100)]  # strictly rising
    assert command in after_each_piece
    pieces = after_each_piece.index(command) + 1
    assert abs(pieces - ticks * tick_s / DT) <= 1


def test_a_15_ms_tick_equals_three_5_ms_ticks(lim):
    lim.reset([0.0])
    run(lim, 0.9, 50)
    twin = make()
    twin.reset([0.0])
    run(twin, 0.9, 50)
    assert lim.step([0.9], 3 * DT)[0] == run(twin, 0.9, 3)[-1]
    assert run(lim, 0.9, 400) == run(twin, 0.9, 400)  # velocity and carry agree too


def test_the_speed_allowed_toward_a_goal_is_read_without_changing_anything(lim):
    lim.reset([0.2])
    run(lim, 0.9, 30)
    twin = make()
    twin.reset([0.2])
    run(twin, 0.9, 30)
    here = lim.command[0]
    k = 0.5 * 1.5 * DT
    braking = -k + math.sqrt(k * k + 2.0 * 1.5 * 0.01)  # about 0.17 rad/s for 0.01 rad
    assert lim.speeds_toward([here]) == (0.0,)
    assert lim.speeds_toward([here + 0.01]) == pytest.approx((braking,))
    assert lim.speeds_toward([here - 0.01]) == pytest.approx((braking,))  # either way
    assert lim.speeds_toward([0.9]) == (0.3,)  # far away: the speed limit
    with pytest.raises(ValueError):
        lim.speeds_toward([math.nan])
    assert run(lim, 0.9, 400) == run(twin, 0.9, 400)  # reading it changed nothing


def test_the_speed_allowed_toward_a_goal_is_taken_after_the_joint_limits(lim):
    lim.reset([0.99])
    assert lim.speeds_toward([5.0]) == lim.speeds_toward([1.0])
    assert lim.speeds_toward([5.0])[0] < 0.3  # 0.01 rad from the limit, it must brake
    lim.reset([1.2])  # outside a limit: it may stay, so no speed further out
    assert lim.speeds_toward([1.5]) == (0.0,)


def test_reset_also_forgets_the_time_carried_over(lim):
    lim.reset([0.0])
    lim.step([0.9], 0.009)  # one piece, 4 ms carried over
    lim.reset([0.0])
    fresh = make()
    fresh.reset([0.0])
    assert run(lim, 0.9, 50, dt=0.006) == run(fresh, 0.9, 50, dt=0.006)
