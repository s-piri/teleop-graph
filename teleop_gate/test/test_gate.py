import dataclasses
import itertools
import math
import random

import pytest
from teleop_contract.arm_config import ArmConfig, load_arm_config, packaged_config_path
from teleop_fakes.arm_model import LaggingArm
from teleop_gate.gate import (
    DEADMAN_RELEASED,
    DEADMAN_STALE,
    FEEDBACK_INVALID,
    FEEDBACK_STALE,
    GATE_TICK_LATE,
    MEASUREMENT_REJECTED,
    MEASUREMENT_TOO_OLD,
    NO_MEASUREMENT_YET,
    NO_REASON,
    RELEASE_DEADMAN_FIRST,
    STOPPED_UNTIL_CLEARED,
    TARGET_INVALID,
    TARGET_STALE,
    WAITING_FOR_DEADMAN,
    WAITING_FOR_THE_ARM,
    WAITING_MIN_S,
    Gate,
    GateOutput,
    GateState,
)
from teleop_gate.limiter import JointLimiter

DT = 0.005  # 200 Hz
TIMEOUT = 0.2
LEAD = 0.1  # max_lead of every joint in the test config
ENGAGED = (GateState.CATCHING_UP, GateState.FOLLOWING)
GOAL = (0.5, 0.5)


def config(**changes):
    """A two-joint config; keyword arguments replace its fields."""
    base = ArmConfig(
        name="test",
        joint_names=("joint1", "joint2"),
        lower=(-1.0, -1.0),
        upper=(1.0, 1.0),
        max_speed=(0.3, 0.3),
        max_accel=(1.5, 1.5),
        max_lead=(LEAD, LEAD),
    )
    return dataclasses.replace(base, **changes)


def waiting_for(*joints):
    return WAITING_FOR_THE_ARM.format(joints=", ".join(joints))


@pytest.fixture
def cfg():
    return config()


@pytest.fixture
def gate(cfg):
    return Gate(cfg)


def engage(gate, t, measured=(0.0, 0.0), target=(0.0, 0.0)):
    """Arm at t and take control at once; return the engaging tick's output."""
    gate.on_measured(measured, t)
    assert gate.arm(t)
    gate.on_deadman(False, t)
    gate.on_deadman(True, t)
    gate.on_target(target, t)
    return gate.tick(t)


def drive(gate, arm, target, seconds, start, *, deadman=True, measure=True):
    """Tick at 200 Hz from start, stepping the arm with each command; return the outputs.

    Every tick feeds the arm's positions as the measurement (unless measure is False), the
    deadman (unless it is None) and the target (unless it is None).
    """
    outputs = []
    for k in range(round(seconds / DT)):
        now = start + k * DT
        if measure:
            gate.on_measured(arm.positions, now)
        if deadman is not None:
            gate.on_deadman(deadman, now)
        if target is not None:
            gate.on_target(target, now)
        out = gate.tick(now)
        arm.step(out.command, DT)
        outputs.append(out)
    return outputs


def split_at_timeout(outputs, start, last_seen):
    """Outputs of ticks clearly before, and clearly after, an input seen at last_seen goes stale."""
    ages = [start + k * DT - last_seen for k in range(len(outputs))]
    before = [o for o, age in zip(outputs, ages) if age < TIMEOUT - DT / 2]
    after = [o for o, age in zip(outputs, ages) if age > TIMEOUT + DT / 2]
    assert before and after
    return before, after


def press_again(gate, arm, target, t):
    """Release and press the deadman at t with fresh data; return that tick's output."""
    gate.on_measured(arm.positions, t)
    gate.on_target(target, t)
    gate.on_deadman(False, t)
    gate.on_deadman(True, t)
    return gate.tick(t)


def test_starts_disarmed_and_sends_nothing(gate):
    assert gate.tick(0.0) == GateOutput(None, GateState.DISARMED, NO_REASON)
    gate.on_measured((0.0, 0.0), DT)
    gate.on_deadman(False, DT)
    gate.on_deadman(True, DT)
    gate.on_target(GOAL, DT)
    assert gate.tick(DT) == GateOutput(None, GateState.DISARMED, NO_REASON)


def test_arming_needs_a_fresh_measurement(gate):
    assert not gate.arm(0.0)
    gate.on_measured((0.0, 0.0), 0.0)
    assert gate.arm(0.0)
    gate.disarm()
    assert not gate.arm(0.3)  # the only measurement is 0.3 s old
    assert gate.tick(0.3) == GateOutput(None, GateState.DISARMED, NO_REASON)


def test_arming_sends_nothing_until_the_deadman_is_pressed(gate):
    arm = LaggingArm((0.0, 0.0))
    gate.on_measured(arm.positions, 0.0)
    assert gate.arm(0.0)
    outputs = drive(gate, arm, GOAL, 0.5, 0.0, deadman=False)
    assert all(o == GateOutput(None, GateState.HOLDING, WAITING_FOR_DEADMAN) for o in outputs)


def test_deadman_held_at_arming_does_not_engage(gate):
    arm = LaggingArm((0.0, 0.0))
    gate.on_deadman(False, 0.0)  # a release before arming does not count
    gate.on_deadman(True, 0.0)
    gate.on_measured(arm.positions, 0.0)
    gate.on_target(GOAL, 0.0)
    assert gate.arm(0.0)
    outputs = drive(gate, arm, GOAL, 0.5, 0.0)
    assert all(o == GateOutput(None, GateState.HOLDING, RELEASE_DEADMAN_FIRST) for o in outputs)
    out = press_again(gate, arm, GOAL, 0.5)
    assert out == GateOutput(arm.positions, GateState.CATCHING_UP, NO_REASON)


def test_first_command_equals_the_measurement(gate):
    out = engage(gate, 0.0, measured=(0.10, -0.20), target=(0.50, 0.50))
    assert out == GateOutput((0.10, -0.20), GateState.CATCHING_UP, NO_REASON)


def test_catches_up_within_the_speed_limit_then_follows(gate):
    arm = LaggingArm((0.0, 0.0))
    first = engage(gate, 0.0, arm.positions, GOAL)
    outputs = drive(gate, arm, GOAL, 5.0, DT)
    commands = [first.command] + [o.command for o in outputs]
    for a, b in itertools.pairwise(commands):
        assert all(abs(cb - ca) <= 0.3 * DT + 1e-9 for ca, cb in zip(a, b))
    assert outputs[0].state == GateState.CATCHING_UP
    assert outputs[-1] == GateOutput(GOAL, GateState.FOLLOWING, NO_REASON)
    assert all(abs(p - g) <= 0.01 for p, g in zip(arm.positions, GOAL))


def test_engaged_ticks_use_the_time_since_the_previous_tick(gate):
    period = 0.01  # 100 Hz instead of 200 Hz
    engage(gate, 0.0, target=(0.9, 0.9))
    commands = []
    for k in range(1, 101):
        now = k * period
        gate.on_measured((0.0, 0.0), now)
        gate.on_deadman(True, now)
        gate.on_target((0.9, 0.9), now)
        commands.append(gate.tick(now).command[0])
    steps = [b - a for a, b in itertools.pairwise(commands)]
    assert max(steps) == pytest.approx(0.3 * period)  # cruising: a full 10 ms step per tick


def test_the_limiter_runs_in_pieces_of_the_gates_period():
    unbounded = config(max_lead=(None, None))
    gate = Gate(unbounded, period_s=0.01)
    twin = JointLimiter(
        unbounded.lower, unbounded.upper, unbounded.max_speed, unbounded.max_accel, period_s=0.01
    )
    engage(gate, 0.0, target=GOAL)
    twin.reset((0.0, 0.0))
    for k in range(1, 101):
        now = k * 0.01
        gate.on_measured((0.0, 0.0), now)
        gate.on_deadman(True, now)
        gate.on_target(GOAL, now)
        assert gate.tick(now).command == twin.step(GOAL, 0.01)


def test_releasing_the_deadman_holds_at_once(gate):
    arm = LaggingArm((0.0, 0.0))
    engage(gate, 0.0, arm.positions, GOAL)
    moving = drive(gate, arm, GOAL, 0.5, DT)
    assert moving[-1].state == GateState.CATCHING_UP
    held = moving[-1].command
    released = drive(gate, arm, GOAL, 0.5, DT + 0.5, deadman=False)
    assert all(o == GateOutput(held, GateState.HOLDING, DEADMAN_RELEASED) for o in released)


def test_pressing_again_restarts_from_the_measurement(gate):
    arm = LaggingArm((0.0, 0.0), stalled=[1])
    engage(gate, 0.0, arm.positions, GOAL)
    moving = drive(gate, arm, GOAL, 0.5, DT)
    held = moving[-1].command
    drive(gate, arm, GOAL, 0.1, DT + 0.5, deadman=False)
    measured = arm.positions
    assert measured != held and measured[1] == 0.0  # the stalled joint never moved
    out = press_again(gate, arm, GOAL, DT + 0.6)
    assert out == GateOutput(measured, GateState.CATCHING_UP, NO_REASON)


def test_a_silent_deadman_counts_as_released_and_needs_a_new_release(gate):
    arm = LaggingArm((0.0, 0.0))
    engage(gate, 0.0, arm.positions, GOAL)
    drive(gate, arm, GOAL, 0.5, DT)  # last deadman message at 0.5 s
    start = DT + 0.5
    silent = drive(gate, arm, GOAL, 0.25, start, deadman=None)
    before, after = split_at_timeout(silent, start, 0.5)
    assert all(o.state in ENGAGED for o in before)
    held = after[0].command
    assert all(o == GateOutput(held, GateState.HOLDING, DEADMAN_STALE) for o in after)
    pressed = drive(gate, arm, GOAL, 0.2, start + 0.25)  # a pressed message alone
    assert all(o == GateOutput(held, GateState.HOLDING, RELEASE_DEADMAN_FIRST) for o in pressed)
    out = press_again(gate, arm, GOAL, start + 0.45)
    assert out == GateOutput(arm.positions, GateState.CATCHING_UP, NO_REASON)


def test_a_stale_target_holds_and_needs_a_new_release(gate):
    arm = LaggingArm((0.0, 0.0))
    engage(gate, 0.0, arm.positions, GOAL)
    drive(gate, arm, GOAL, 0.5, DT)  # last target at 0.5 s
    start = DT + 0.5
    silent = drive(gate, arm, None, 0.25, start)
    before, after = split_at_timeout(silent, start, 0.5)
    assert all(o.state in ENGAGED for o in before)
    held = after[0].command
    assert all(o == GateOutput(held, GateState.HOLDING, TARGET_STALE) for o in after)
    resumed = drive(gate, arm, GOAL, 0.2, start + 0.25)  # targets return, deadman still held
    assert all(o == GateOutput(held, GateState.HOLDING, RELEASE_DEADMAN_FIRST) for o in resumed)
    out = press_again(gate, arm, GOAL, start + 0.45)
    assert out == GateOutput(arm.positions, GateState.CATCHING_UP, NO_REASON)


def test_stale_feedback_stops_and_latches(gate):
    arm = LaggingArm((0.0, 0.0))
    engage(gate, 0.0, arm.positions, GOAL)
    following = drive(gate, arm, GOAL, 3.0, DT)  # last measurement at 3.0 s
    assert following[-1].state == GateState.FOLLOWING
    start = DT + 3.0
    silent = drive(gate, arm, (-0.5, -0.5), 0.25, start, measure=False)
    before, after = split_at_timeout(silent, start, 3.0)
    assert all(o.state == GateState.CATCHING_UP for o in before)
    held = after[0].command
    assert held != following[-1].command  # it moved while feedback was fresh
    assert all(o == GateOutput(held, GateState.STOPPED, FEEDBACK_STALE) for o in after)
    fresh = drive(gate, arm, (-0.5, -0.5), 0.1, start + 0.25, deadman=False)
    fresh += drive(gate, arm, (-0.5, -0.5), 0.1, start + 0.35)
    assert all(o == GateOutput(held, GateState.STOPPED, FEEDBACK_STALE) for o in fresh)
    assert not gate.arm(start + 0.45)


def test_stop_survives_disarm_and_clear_only_works_disarmed(gate):
    assert engage(gate, 0.0, (0.1, -0.1), (0.1, -0.1)).state == GateState.FOLLOWING
    gate.stop("operator stop")

    def feed(t, pressed=True):
        gate.on_measured((0.1, -0.1), t)
        gate.on_deadman(pressed, t)
        gate.on_target((0.1, -0.1), t)

    feed(DT)
    assert gate.tick(DT) == GateOutput((0.1, -0.1), GateState.STOPPED, "operator stop")
    assert not gate.clear()
    feed(2 * DT)
    assert gate.tick(2 * DT) == GateOutput((0.1, -0.1), GateState.STOPPED, "operator stop")
    gate.disarm()
    feed(3 * DT)
    assert gate.tick(3 * DT) == GateOutput(None, GateState.STOPPED, "operator stop")
    assert not gate.arm(3 * DT)
    assert gate.clear()
    feed(4 * DT)
    assert gate.tick(4 * DT) == GateOutput(None, GateState.DISARMED, NO_REASON)
    assert gate.arm(4 * DT)
    feed(5 * DT, pressed=False)
    assert gate.tick(5 * DT) == GateOutput(None, GateState.HOLDING, WAITING_FOR_DEADMAN)


@pytest.mark.parametrize("phase", ["disarmed", "holding", "engaged"])
def test_stop_latches_from_any_state(gate, phase):
    gate.on_measured((0.1, -0.1), 0.0)
    if phase == "holding":
        assert gate.arm(0.0)
    if phase == "engaged":
        engage(gate, 0.0, (0.1, -0.1), GOAL)
    gate.stop("operator stop")
    gate.on_measured((0.1, -0.1), DT)
    gate.on_deadman(False, DT)
    gate.on_deadman(True, DT)
    gate.on_target(GOAL, DT)
    expected = (0.1, -0.1) if phase == "engaged" else None
    assert gate.tick(DT) == GateOutput(expected, GateState.STOPPED, "operator stop")
    assert not gate.arm(DT)


def test_deadman_held_through_stop_and_clear_does_not_engage(gate):
    arm = LaggingArm((0.0, 0.0))
    engage(gate, 0.0, arm.positions, GOAL)
    drive(gate, arm, GOAL, 0.3, DT)
    t = DT + 0.3
    gate.stop("operator stop")
    gate.disarm()
    assert gate.clear()
    assert gate.arm(t)
    held = drive(gate, arm, GOAL, 0.3, t)  # the deadman stays pressed throughout
    assert all(o == GateOutput(None, GateState.HOLDING, RELEASE_DEADMAN_FIRST) for o in held)
    out = press_again(gate, arm, GOAL, t + 0.3)
    assert out == GateOutput(arm.positions, GateState.CATCHING_UP, NO_REASON)


@pytest.mark.parametrize(
    "bad",
    [(math.nan, 0.1), (0.1, math.inf), (0.1, -math.inf), (0.1,), (0.1, 0.1, 0.1), ()],
)
def test_nan_target_is_ignored(cfg, bad):
    gate, twin = Gate(cfg), Gate(cfg)
    arm, twin_arm = LaggingArm((0.0, 0.0)), LaggingArm((0.0, 0.0))
    for g, a in ((gate, arm), (twin, twin_arm)):
        engage(g, 0.0, a.positions, GOAL)
        drive(g, a, GOAL, 0.3, DT)  # last valid target at 0.3 s
    start = DT + 0.3
    outputs = drive(gate, arm, bad, 0.3, start)  # a bad target every tick
    twin_outputs = drive(twin, twin_arm, None, 0.3, start)  # no target at all
    assert [o.command for o in outputs] == [o.command for o in twin_outputs]
    before, after = split_at_timeout(outputs, start, 0.3)
    assert all(o.state in ENGAGED for o in before)
    assert before == split_at_timeout(twin_outputs, start, 0.3)[0]
    held = after[0].command
    assert all(o == GateOutput(held, GateState.HOLDING, TARGET_INVALID) for o in after)
    quiet_start = start + 0.3  # the last bad target was one tick earlier
    quiet = drive(gate, arm, None, 0.25, quiet_start)
    _, later = split_at_timeout(quiet, quiet_start, quiet_start - DT)
    assert all(o == GateOutput(held, GateState.HOLDING, TARGET_STALE) for o in later)


@pytest.mark.parametrize(
    ("engaged_before", "pressed", "reason"),
    [
        (True, False, DEADMAN_RELEASED),
        (False, False, WAITING_FOR_DEADMAN),
        (False, True, RELEASE_DEADMAN_FIRST),  # held since before arming
    ],
)
def test_an_ignored_bad_target_does_not_hide_the_deadman_reason(
    gate, engaged_before, pressed, reason
):
    arm = LaggingArm((0.0, 0.0))
    held = None
    if engaged_before:
        engage(gate, 0.0, arm.positions, GOAL)
        held = drive(gate, arm, GOAL, 0.3, DT)[-1].command
    else:
        gate.on_deadman(pressed, 0.0)
        gate.on_measured(arm.positions, 0.0)
        assert gate.arm(0.0)
    t = DT + 0.3
    gate.on_measured(arm.positions, t)
    gate.on_target(GOAL, t)  # a fresh valid target: the target is not what blocks
    gate.on_target((math.nan, 0.1), t)  # the newest target is bad, and ignored
    gate.on_deadman(pressed, t)
    assert gate.tick(t) == GateOutput(held, GateState.HOLDING, reason)


@pytest.mark.parametrize("valid_target_too", [True, False])
def test_a_stale_deadman_is_reported_before_a_bad_target(gate, valid_target_too):
    arm = LaggingArm((0.0, 0.0))
    engage(gate, 0.0, arm.positions, GOAL)
    drive(gate, arm, GOAL, 0.5, DT)  # last deadman message at 0.5 s
    start = DT + 0.5
    outputs = []
    for k in range(round(0.25 / DT)):
        now = start + k * DT
        gate.on_measured(arm.positions, now)
        if valid_target_too:
            gate.on_target(GOAL, now)
        gate.on_target((math.nan, 0.1), now)
        out = gate.tick(now)
        arm.step(out.command, DT)
        outputs.append(out)
    _, after = split_at_timeout(outputs, start, 0.5)
    held = after[0].command
    assert all(o == GateOutput(held, GateState.HOLDING, DEADMAN_STALE) for o in after)


@pytest.mark.parametrize(
    "bad", [(math.nan, 0.0), (0.0, math.inf), (0.0, -math.inf), (0.0,), (0.0, 0.0, 0.0), ()]
)
def test_nan_or_short_measurement_stops_the_gate(gate, bad):
    arm = LaggingArm((0.0, 0.0))
    engage(gate, 0.0, arm.positions, GOAL)
    held = drive(gate, arm, GOAL, 0.3, DT)[-1].command
    t = DT + 0.3
    gate.on_measured(bad, t)
    gate.on_deadman(True, t)
    gate.on_target(GOAL, t)
    assert gate.tick(t) == GateOutput(held, GateState.STOPPED, FEEDBACK_INVALID)
    later = drive(gate, arm, GOAL, 0.3, t + DT)  # valid measurements again
    assert all(o == GateOutput(held, GateState.STOPPED, FEEDBACK_INVALID) for o in later)


def test_a_bad_measurement_while_holding_also_stops(gate):
    gate.on_measured((0.0, 0.0), 0.0)
    assert gate.arm(0.0)
    gate.on_measured((math.nan, 0.0), DT)
    assert gate.tick(DT) == GateOutput(None, GateState.STOPPED, FEEDBACK_INVALID)


def test_a_bad_measurement_while_disarmed_is_only_not_accepted(gate):
    gate.on_measured((0.0, 0.0), 0.0)
    gate.on_measured((math.nan, 0.0), DT)
    assert not gate.arm(DT)  # the earlier valid measurement no longer counts
    assert gate.tick(DT) == GateOutput(None, GateState.DISARMED, NO_REASON)
    gate.on_measured((0.0, 0.0), 2 * DT)
    assert gate.arm(2 * DT)


def test_arming_again_while_armed_changes_nothing(cfg):
    gate, twin = Gate(cfg), Gate(cfg)
    arm, twin_arm = LaggingArm((0.0, 0.0)), LaggingArm((0.0, 0.0))
    for g, a in ((gate, arm), (twin, twin_arm)):
        engage(g, 0.0, a.positions, GOAL)
        drive(g, a, GOAL, 0.3, DT)
    t = DT + 0.3
    assert gate.arm(t)
    assert drive(gate, arm, GOAL, 0.3, t) == drive(twin, twin_arm, GOAL, 0.3, t)


def assert_within_the_speed_limit(first, outputs):
    commands = [first] + [o.command for o in outputs]
    for a, b in itertools.pairwise(commands):
        assert all(abs(cb - ca) <= 0.3 * DT + 1e-9 for ca, cb in zip(a, b))


def test_a_stalled_joint_waits_within_its_bound_and_is_not_a_fault(gate):
    arm = LaggingArm((0.0, 0.0), stalled=[1])
    first = engage(gate, 0.0, arm.positions, GOAL)
    outputs = drive(gate, arm, GOAL, 5.0, DT)
    assert_within_the_speed_limit(first.command, outputs)  # the bound is reached by braking
    assert all(o.state == GateState.CATCHING_UP for o in outputs)  # never following, no stop
    assert outputs[-1] == GateOutput((0.5, LEAD), GateState.CATCHING_UP, waiting_for("joint2"))
    assert arm.positions[1] == 0.0


def test_a_stalled_gripper_without_a_bound_is_not_a_fault():
    gate = Gate(config(joint_names=("joint1", "gripper"), max_lead=(LEAD, None)))
    arm = LaggingArm((0.0, 0.0), stalled=[1])  # a jaw closed on an object
    engage(gate, 0.0, arm.positions, GOAL)
    outputs = drive(gate, arm, GOAL, 5.0, DT)
    assert all(o.state in ENGAGED for o in outputs)
    assert all(o.reason == NO_REASON for o in outputs)
    assert outputs[-1] == GateOutput(GOAL, GateState.FOLLOWING, NO_REASON)
    assert arm.positions[1] == 0.0


def test_an_arm_that_does_not_move_is_never_led_further_than_the_bound(gate):
    arm = LaggingArm((0.0, 0.0), stalled=[0, 1])  # not enabled, say, while the deadman is held
    first = engage(gate, 0.0, arm.positions, GOAL)
    outputs = drive(gate, arm, GOAL, 5.0, DT)
    assert_within_the_speed_limit(first.command, outputs)
    for o in outputs:
        assert all(abs(sent - 0.0) <= LEAD + 1e-9 for sent in o.command)
    assert all(o.state == GateState.CATCHING_UP for o in outputs)  # never following, no stop
    assert outputs[-1] == GateOutput(
        (LEAD, LEAD), GateState.CATCHING_UP, waiting_for("joint1", "joint2")
    )


SLOW_ARM_TARGET = (1.0, 0.0)
SLOW_ARM_ACTS_AT = 3.0


def slow_arm_until_the_operator_acts():
    """Gate limit 0.3 rad/s, an arm that moves at most 0.15 rad/s, target 1.0 rad on joint1."""
    gate = Gate(config(lower=(-3.0, -3.0), upper=(3.0, 3.0)))
    arm = LaggingArm((0.0, 0.0), max_speed=0.15)
    engage(gate, 0.0, arm.positions, SLOW_ARM_TARGET)
    before = drive(gate, arm, SLOW_ARM_TARGET, SLOW_ARM_ACTS_AT, DT)
    assert all(o.state != GateState.FOLLOWING for o in before)
    assert before[-1].state == GateState.CATCHING_UP
    assert before[-1].reason == waiting_for("joint1")
    return gate, arm, before[-1].command


def test_releasing_the_deadman_stops_a_slow_arm_within_the_bound():
    gate, arm, held = slow_arm_until_the_operator_acts()
    at_release = arm.positions[0]
    after = drive(gate, arm, SLOW_ARM_TARGET, 10.0, SLOW_ARM_ACTS_AT + DT, deadman=False)
    assert all(o == GateOutput(held, GateState.HOLDING, DEADMAN_RELEASED) for o in after)
    assert arm.positions[0] - at_release <= LEAD + 0.001


def test_a_stop_stops_a_slow_arm_within_the_bound():
    gate, arm, held = slow_arm_until_the_operator_acts()
    at_stop = arm.positions[0]
    gate.stop("operator stop")
    after = drive(gate, arm, SLOW_ARM_TARGET, 10.0, SLOW_ARM_ACTS_AT + DT)
    assert all(o == GateOutput(held, GateState.STOPPED, "operator stop") for o in after)
    assert arm.positions[0] - at_stop <= LEAD + 0.001


def noisy_run(gate, arm, targets, *, noise=0.0, every=1, tick_s=DT, seed=0):
    """Engage at 0, then tick every tick_s with the deadman held, measuring the arm with
    seeded gaussian noise (rms ``noise``) on every ``every``-th tick only.

    ``targets`` is a list of (target, seconds), followed in turn; returns the outputs
    after the engaging tick.
    """
    rng = random.Random(seed)

    def measured():
        return tuple(p + rng.gauss(0.0, noise) for p in arm.positions)

    engage(gate, 0.0, measured(), targets[0][0])
    outputs = []
    k = 0
    for target, seconds in targets:
        for _ in range(round(seconds / tick_s)):
            k += 1
            now = k * tick_s
            if k % every == 0:
                gate.on_measured(measured(), now)
            gate.on_deadman(True, now)
            gate.on_target(target, now)
            out = gate.tick(now)
            arm.step(out.command, tick_s)
            outputs.append(out)
    return outputs


def changes(outputs):
    """How many times (state, reason) changes from one output to the next."""
    return sum(
        1 for a, b in itertools.pairwise(outputs) if (a.state, a.reason) != (b.state, b.reason)
    )


def assert_steady_once_held(outputs, reason):
    """Once the bound is first shown holding the arm back it says so steadily to the end."""
    shown = [i for i, o in enumerate(outputs) if o.reason]
    assert shown, "the bound never held the arm back"
    held = outputs[shown[0] :]
    assert held[0].reason == reason
    assert changes(held) <= 2, changes(held)
    assert held[-1] == GateOutput(held[-1].command, GateState.CATCHING_UP, reason)


@pytest.mark.parametrize("noise", [0.0, 7.5e-4], ids=["clean", "0.75 mrad"])
def test_the_bound_is_never_active_for_the_default_fake_arm_at_the_starting_limits(noise):
    nero = load_arm_config(packaged_config_path("nero"))
    gate = Gate(nero)
    arm = LaggingArm((0.0,) * len(nero.joint_names))  # time constant 0.08 s, no own speed limit
    out = (0.8,) * 7 + (0.08,)
    back = (-0.7,) * 7 + (0.0,)
    outputs = noisy_run(gate, arm, [(out, 6.0), (back, 6.0)], noise=noise)
    assert all(o.reason == NO_REASON for o in outputs)
    assert all(o.state in ENGAGED for o in outputs)
    assert outputs[-1] == GateOutput(back, GateState.FOLLOWING, NO_REASON)


@pytest.mark.parametrize(("speed", "accel", "waits"), [(0.5, 2.5, False), (0.5, 1.5, True)])
def test_the_bound_holds_back_a_healthy_arm_only_past_the_speed_nero_yaml_gives(
    speed, accel, waits
):
    # nero.yaml: a healthy arm trailing by T = 0.08 s can be led at up to
    # -a*T + sqrt(a^2*T^2 + 2*a*max_lead): about 0.44 rad/s at 1.5 rad/s^2, 0.53 at 2.5.
    nero = load_arm_config(packaged_config_path("nero"))
    arm_joints = len(nero.joint_names) - 1  # the gripper keeps its own limits
    raised = dataclasses.replace(
        nero,
        max_speed=(speed,) * arm_joints + nero.max_speed[arm_joints:],
        max_accel=(accel,) * arm_joints + nero.max_accel[arm_joints:],
    )
    arm = LaggingArm((0.0,) * len(nero.joint_names))  # time constant 0.08 s
    move = (0.8,) * arm_joints + (0.0,)
    outputs = noisy_run(Gate(raised), arm, [(move, 6.0)])
    assert outputs[-1] == GateOutput(move, GateState.FOLLOWING, NO_REASON)  # a whole move
    shown = {o.reason for o in outputs} - {NO_REASON}
    assert shown == ({waiting_for(*nero.joint_names[:arm_joints])} if waits else set())


def test_a_target_beyond_a_joint_limit_is_not_blamed_on_the_arm(gate):
    arm = LaggingArm((0.95, 0.0))
    engage(gate, 0.0, arm.positions, (5.0, 0.0))  # more than max_lead beyond the 1.0 limit
    outputs = drive(gate, arm, (5.0, 0.0), 3.0, DT)
    assert outputs[-1] == GateOutput((1.0, 0.0), GateState.CATCHING_UP, NO_REASON)


# The lead bound refuses motion further from the measurement, as a joint limit refuses
# motion further out; it never moves the command toward the measurement on its own.


def test_a_wrong_but_finite_measurement_does_not_move_the_command(gate):
    arm = LaggingArm((0.8, 0.0))
    engage(gate, 0.0, arm.positions, (0.8, 0.0))
    before = drive(gate, arm, (0.8, 0.0), 1.0, DT)
    assert before[-1] == GateOutput((0.8, 0.0), GateState.FOLLOWING, NO_REASON)
    outputs = []
    for k in range(round(3.0 / DT)):  # joint1 now reads 0.0: a driver fault or a unit slip
        now = DT + 1.0 + k * DT
        gate.on_measured((0.0, arm.positions[1]), now)
        gate.on_deadman(True, now)
        gate.on_target((0.8, 0.0), now)
        out = gate.tick(now)
        arm.step(out.command, DT)
        outputs.append(out)
    assert all(o.command == (0.8, 0.0) for o in outputs)
    # following says the command has reached the leader's target, not that the arm is there
    assert all(o.state == GateState.FOLLOWING for o in outputs)


SAG = 0.12  # more than max_lead


def sagging(gate, command, target, seconds, start):
    """Tick with joint1 measured SAG below the previous command, as an arm that settles
    short under load would read; return the outputs."""
    outputs = []
    for k in range(round(seconds / DT)):
        now = start + k * DT
        gate.on_measured((command[0] - SAG, command[1]), now)
        gate.on_deadman(True, now)
        gate.on_target(target, now)
        out = gate.tick(now)
        command = out.command
        outputs.append(out)
    return outputs


def test_an_arm_that_settles_further_off_than_the_bound_does_not_walk_the_command(gate):
    first = engage(gate, 0.0, (0.5, 0.0), (0.5, 0.0))
    outputs = sagging(gate, first.command, (0.5, 0.0), 10.0, DT)
    assert all(o.command == (0.5, 0.0) for o in outputs)


def test_beyond_the_bound_motion_away_from_the_arm_is_refused_and_toward_it_followed(gate):
    first = engage(gate, 0.0, (0.5, 0.0), (0.5, 0.0))
    settled = sagging(gate, first.command, (0.5, 0.0), 1.0, DT)
    away = sagging(gate, settled[-1].command, (0.6, 0.0), 2.0, DT + 1.0)
    assert all(o.command == (0.5, 0.0) for o in away)
    assert away[-1] == GateOutput((0.5, 0.0), GateState.CATCHING_UP, waiting_for("joint1"))
    toward = sagging(gate, away[-1].command, (0.4, 0.0), 2.0, DT + 3.0)
    assert all(0.4 <= o.command[0] <= 0.5 for o in toward)
    assert_within_the_speed_limit(away[-1].command, toward)
    assert toward[-1] == GateOutput((0.4, 0.0), GateState.FOLLOWING, NO_REASON)


# "waiting for the arm" is decided from the gate's state, so it holds steady through
# measurement noise, slow feedback and ticks that run no piece of the limiter.


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("noise", [1e-4, 7.5e-4], ids=["0.1 mrad", "0.75 mrad"])
@pytest.mark.parametrize("target", [1.0, 0.11])
def test_waiting_for_a_stalled_arm_is_steady_under_measurement_noise(target, noise, seed):
    gate = Gate(config())
    arm = LaggingArm((0.0, 0.0), stalled=[0, 1])
    outputs = noisy_run(gate, arm, [((target, 0.0), 5.0)], noise=noise, seed=seed)
    assert all(o.state != GateState.FOLLOWING for o in outputs)
    assert_steady_once_held(outputs, waiting_for("joint1"))


@pytest.mark.parametrize("noise", [0.0, 7.5e-4], ids=["clean", "0.75 mrad"])
def test_waiting_for_a_slow_arm_is_steady_with_feedback_every_fourth_tick(noise):
    gate = Gate(config(lower=(-3.0, -3.0), upper=(3.0, 3.0)))
    arm = LaggingArm((0.0, 0.0), max_speed=0.15)
    outputs = noisy_run(gate, arm, [(SLOW_ARM_TARGET, 3.0)], noise=noise, every=4)
    assert all(o.state != GateState.FOLLOWING for o in outputs)
    assert_steady_once_held(outputs, waiting_for("joint1"))


@pytest.mark.parametrize("target", [1.0, 0.11])
def test_waiting_for_a_stalled_arm_is_steady_with_4_ms_ticks_at_the_5_ms_period(target):
    gate = Gate(config())
    arm = LaggingArm((0.0, 0.0), stalled=[0, 1])
    outputs = noisy_run(gate, arm, [((target, 0.0), 5.0)], tick_s=0.004)
    assert all(o.state != GateState.FOLLOWING for o in outputs)
    assert_steady_once_held(outputs, waiting_for("joint1"))


def test_the_waiting_reason_stays_a_while_and_is_never_shown_with_following():
    gate = Gate(config())
    arm = LaggingArm((0.0, 0.0), stalled=[0, 1])
    inside = (0.05, 0.0)  # within the bound: once asked for, nothing holds the command back
    outputs = noisy_run(gate, arm, [((1.0, 0.0), 2.0), (inside, 1.0)])
    held, after = outputs[:400], outputs[400:]
    assert held[-1].reason == waiting_for("joint1")  # the last tick held back, at 2.0 s
    ages = [(k + 1) * DT for k in range(len(after))]  # time since that tick
    shown = [o for o, age in zip(after, ages) if age < WAITING_MIN_S - DT / 2]
    cleared = [o for o, age in zip(after, ages) if age > WAITING_MIN_S + DT / 2]
    assert all(o.state == GateState.CATCHING_UP for o in shown)
    assert all(o.reason == waiting_for("joint1") for o in shown)
    assert shown[-1].command == inside  # the command arrived while the reason was still shown
    assert all(o == GateOutput(inside, GateState.FOLLOWING, NO_REASON) for o in cleared)


def test_arming_with_no_measurement_ever_says_which_topic_to_check(gate):
    assert not gate.arm(0.0)
    assert gate.arm_refusal(0.0) == NO_MEASUREMENT_YET
    assert "feedback/joint_states" in NO_MEASUREMENT_YET
    assert "arm driver" in NO_MEASUREMENT_YET


def test_arming_with_an_old_measurement_gives_its_age(gate):
    gate.on_measured((0.0, 0.0), 0.0)
    assert not gate.arm(0.31)
    assert gate.arm_refusal(0.31) == MEASUREMENT_TOO_OLD.format(age=0.31, limit=TIMEOUT)
    assert "0.31 s old" in gate.arm_refusal(0.31)


@pytest.mark.parametrize(
    ("positions", "names", "problem"),
    [
        ((0.0,), ("joint1",), "it lacks joint2"),
        ((0.0,), ("joint1", "joint2"), "it has 1 positions for 2 names"),
        ((0.0, 0.0), ("joint1", "joint1"), "it names joint1 more than once"),
        ((math.nan, 0.0), ("joint1", "joint2"), "joint1 is not finite (nan)"),
        ((0.0, math.inf), None, "joint2 is not finite (inf)"),
        ((0.0, 0.0, 0.0), None, "it has 3 positions for 2 joints"),
    ],
)
def test_arming_after_a_rejected_measurement_says_why_it_was_rejected(
    gate, positions, names, problem
):
    gate.on_measured((0.0, 0.0), 0.0)  # a good one first: only the newest counts
    assert gate.on_measured(positions, DT, names=names) == problem
    assert not gate.arm(DT)
    assert gate.arm_refusal(DT) == MEASUREMENT_REJECTED.format(problem=problem)
    assert gate.on_measured((0.0, 0.0), 2 * DT, names=("joint2", "joint1")) == ""
    assert gate.arm_refusal(2 * DT) == ""
    assert gate.arm(2 * DT)


def test_arming_while_stopped_gives_the_reason_and_says_to_disarm_then_clear(gate):
    gate.on_measured((0.0, 0.0), 0.0)
    gate.stop(FEEDBACK_STALE)
    assert not gate.arm(0.0)
    refusal = gate.arm_refusal(0.0)
    assert refusal == STOPPED_UNTIL_CLEARED.format(reason=FEEDBACK_STALE)
    assert FEEDBACK_STALE in refusal
    assert refusal.index("gate/disarm") < refusal.index("gate/clear")


def test_messages_matched_by_name_are_accepted_in_any_order(gate):
    assert gate.on_measured((-0.2, 9.0, 0.1), 0.0, names=("joint2", "extra", "joint1")) == ""
    assert gate.arm(0.0)
    gate.on_deadman(False, 0.0)
    gate.on_deadman(True, 0.0)
    assert gate.on_target((0.5, -0.4), 0.0, names=("joint2", "joint1")) == ""
    assert gate.tick(0.0) == GateOutput((0.1, -0.2), GateState.CATCHING_UP, NO_REASON)
    gate.on_measured((-0.2, 0.1), DT, names=("joint2", "joint1"))
    gate.on_deadman(True, DT)
    gate.on_target((0.5, -0.4), DT, names=("joint2", "joint1"))
    command = gate.tick(DT).command
    assert command[0] < 0.1 and command[1] > -0.2  # toward joint1 -0.4, joint2 0.5


def test_a_target_rejected_by_name_is_ignored_and_says_why(gate):
    arm = LaggingArm((0.0, 0.0))
    engage(gate, 0.0, arm.positions, GOAL)
    held = drive(gate, arm, GOAL, 0.3, DT)[-1].command
    start = DT + 0.3
    outputs = []
    for k in range(round(0.25 / DT)):
        now = start + k * DT
        gate.on_measured(arm.positions, now)
        gate.on_deadman(True, now)
        assert gate.on_target((0.5,), now, names=("joint1",)) == "it lacks joint2"
        outputs.append(gate.tick(now))
    before, after = split_at_timeout(outputs, start, 0.3)
    assert all(o.state in ENGAGED for o in before)  # still following the last valid target
    assert before[0].command != held
    assert all(o == GateOutput(after[0].command, GateState.HOLDING, TARGET_INVALID) for o in after)


def test_a_late_gate_tick_is_named_as_such_not_as_stale_feedback(gate):
    arm = LaggingArm((0.0, 0.0))
    engage(gate, 0.0, arm.positions, GOAL)
    held = drive(gate, arm, GOAL, 0.5, DT)[-1].command  # last tick and measurement at 0.5 s
    late = 0.5 + 0.3  # the gate's process paused: no tick and no callback for 0.3 s
    assert gate.tick(late) == GateOutput(held, GateState.STOPPED, GATE_TICK_LATE)


def test_a_stop_keeps_its_first_reason_while_latched(gate):
    engage(gate, 0.0, (0.1, -0.1), (0.1, -0.1))
    gate.stop(FEEDBACK_STALE)
    gate.stop("operator stop")
    gate.on_measured((0.1, -0.1), DT)
    assert gate.tick(DT) == GateOutput((0.1, -0.1), GateState.STOPPED, FEEDBACK_STALE)
    gate.disarm()
    assert gate.clear()
    gate.stop("operator stop")  # a new stop after clearing has its own reason
    assert gate.tick(2 * DT) == GateOutput(None, GateState.STOPPED, "operator stop")


def test_an_output_describes_itself_in_one_line():
    assert GateOutput(None, GateState.HOLDING, DEADMAN_RELEASED).describe() == (
        "holding: deadman released"
    )
    assert GateOutput(None, GateState.DISARMED, NO_REASON).describe() == "disarmed"


@pytest.mark.parametrize(
    "change", [{"joint_names": ("joint1",)}, {"lower": (-1.0,)}, {"max_lead": (LEAD,)}]
)
def test_a_config_with_mismatched_lengths_is_refused(change):
    with pytest.raises(ValueError):
        Gate(config(**change))
