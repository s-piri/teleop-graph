import itertools
import math

import pytest
from teleop_contract.arm_config import ArmConfig
from teleop_fakes.arm_model import LaggingArm
from teleop_gate.gate import (
    DEADMAN_RELEASED,
    DEADMAN_STALE,
    FEEDBACK_INVALID,
    FEEDBACK_STALE,
    NO_REASON,
    RELEASE_DEADMAN_FIRST,
    TARGET_INVALID,
    TARGET_STALE,
    WAITING_FOR_DEADMAN,
    Gate,
    GateOutput,
    GateState,
)

DT = 0.005  # 200 Hz
TIMEOUT = 0.2
ENGAGED = (GateState.CATCHING_UP, GateState.FOLLOWING)
GOAL = (0.5, 0.5)


@pytest.fixture
def cfg():
    return ArmConfig(
        name="test",
        joint_names=("joint1", "joint2"),
        lower=(-1.0, -1.0),
        upper=(1.0, 1.0),
        max_speed=(0.3, 0.3),
        max_accel=(1.5, 1.5),
    )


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


def test_a_stalled_joint_is_not_a_fault(gate):
    arm = LaggingArm((0.0, 0.0), stalled=[1])
    engage(gate, 0.0, arm.positions, GOAL)
    outputs = drive(gate, arm, GOAL, 5.0, DT)
    assert all(o.state in ENGAGED for o in outputs)
    assert outputs[-1].state == GateState.FOLLOWING
    assert outputs[-1].command[1] == 0.5
    assert arm.positions[1] == 0.0


def test_a_config_with_mismatched_lengths_is_refused():
    config = ArmConfig(
        name="test",
        joint_names=("joint1",),
        lower=(-1.0, -1.0),
        upper=(1.0, 1.0),
        max_speed=(0.3, 0.3),
        max_accel=(1.5, 1.5),
    )
    with pytest.raises(ValueError):
        Gate(config)
