"""The gate: the only thing allowed to command the arm. A ROS-free state machine.

It starts disarmed and sends nothing. While armed it follows the target only while
the deadman is held, starting every engagement from the arm's measured position and
approaching the target through the joint limiter. Motion that would take the command
further than a joint's ``max_lead`` from the newest measurement is refused, so an arm
that trails the command moves at most that far once the command is held; like the
joint limits, the bound never moves the command toward the measurement on its own.
A stale deadman or target holds the last command and needs a new release; stale or
invalid feedback latches a stop that is cleared only while disarmed.

Every ``now`` is monotonic seconds supplied by the caller; the gate never reads a
clock. An input is fresh when it was received within ``timeout_s`` of that ``now``.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from teleop_contract.arm_config import ArmConfig, match_positions
from teleop_contract.names import ARM_SERVICE, CLEAR_SERVICE, DISARM_SERVICE, MEASURED_TOPIC

from teleop_gate.limiter import JointLimiter

NO_REASON = ""
WAITING_FOR_DEADMAN = "waiting for the deadman"
RELEASE_DEADMAN_FIRST = "release the deadman first"
DEADMAN_RELEASED = "deadman released"
DEADMAN_STALE = "deadman stale"
TARGET_STALE = "target stale"
TARGET_INVALID = "target invalid"
FEEDBACK_STALE = "feedback stale"
FEEDBACK_INVALID = "feedback invalid"
GATE_TICK_LATE = "gate tick late"
WAITING_FOR_THE_ARM = "waiting for the arm: {joints}"
WAITING_MIN_S = 0.5  # once shown, "waiting for the arm" stays at least this long

# Why arm() or clear() was refused, said to the operator: what is happening, what to do.
NO_MEASUREMENT_YET = (
    f"no measurement has arrived on {MEASURED_TOPIC}; check that the arm driver is running"
    " and publishing there"
)
MEASUREMENT_TOO_OLD = (
    f"the newest measurement on {MEASURED_TOPIC} is {{age:.2f}} s old, past the {{limit:g}} s"
    " limit; check that the arm driver is still publishing"
)
MEASUREMENT_REJECTED = f"the newest measurement on {MEASURED_TOPIC} was rejected: {{problem}}"
STOPPED_UNTIL_CLEARED = (
    f"the gate is stopped ({{reason}}); call {DISARM_SERVICE}, then {CLEAR_SERVICE}, then"
    f" {ARM_SERVICE} again"
)
DISARM_BEFORE_CLEAR = f"the gate is armed; call {DISARM_SERVICE} first, then {CLEAR_SERVICE}"


class GateState(str, Enum):
    DISARMED = "disarmed"
    HOLDING = "holding"
    CATCHING_UP = "catching up"
    FOLLOWING = "following"
    STOPPED = "stopped"


@dataclass(frozen=True)
class GateOutput:
    command: tuple[float, ...] | None
    state: GateState
    reason: str

    def describe(self) -> str:
        """The state and its reason as one line, such as ``holding: deadman released``."""
        return f"{self.state.value}: {self.reason}" if self.reason else self.state.value


class Gate:
    def __init__(
        self,
        config: ArmConfig,
        *,
        timeout_s: float = 0.2,
        follow_tolerance: float = 0.02,
        period_s: float = 0.005,
    ) -> None:
        """``period_s`` is the nominal tick period: the limiter moves in pieces of it."""
        self._joint_names = tuple(config.joint_names)
        self._joints = len(self._joint_names)
        for field in ("lower", "max_lead"):
            if len(getattr(config, field)) != self._joints:
                raise ValueError(f"config has {self._joints} joint names but {field} does not")
        self._max_lead = tuple(config.max_lead)
        self._limiter = JointLimiter(
            config.lower, config.upper, config.max_speed, config.max_accel, period_s=period_s
        )
        self._timeout_s = float(timeout_s)
        self._follow_tolerance = float(follow_tolerance)

        self._armed = False
        self._stopped = False  # the stop latch: survives disarm, cleared only while disarmed
        self._stop_reason = NO_REASON
        self._engaged = False
        self._engaged_since_arming = False
        self._needs_release = True
        self._last_command: tuple[float, ...] | None = None
        self._last_tick: float | None = None
        # per joint, when the lead bound last held it back during this engagement
        self._held_back_at: list[float | None] = [None] * self._joints

        self._measured: tuple[float, ...] | None = None
        self._measured_at: float | None = None
        self._measured_problem = ""  # why the newest measurement was rejected, if it was
        self._target: tuple[float, ...] | None = None
        self._target_at: float | None = None
        self._invalid_target_at: float | None = None  # set while the newest target was invalid
        self._deadman_pressed = False
        self._deadman_at: float | None = None

    def arm(self, now: float) -> bool:
        if self.arm_refusal(now):
            return False
        if self._armed:
            return True
        self._armed = True
        self._engaged = False
        self._engaged_since_arming = False
        self._needs_release = True
        self._last_command = None
        return True

    def arm_refusal(self, now: float) -> str:
        """Why ``arm(now)`` is refused, as a sentence for the operator; "" if it is not."""
        if self._stopped:
            return STOPPED_UNTIL_CLEARED.format(reason=self._stop_reason)
        if self._measured_problem:
            return MEASUREMENT_REJECTED.format(problem=self._measured_problem)
        if self._measured_at is None:
            return NO_MEASUREMENT_YET
        if not self._fresh(self._measured_at, now):
            return MEASUREMENT_TOO_OLD.format(age=now - self._measured_at, limit=self._timeout_s)
        return ""

    def disarm(self) -> None:
        self._armed = False
        self._engaged = False
        self._last_command = None

    def stop(self, reason: str) -> None:
        """Latch a stop. While latched, a later stop keeps the first reason."""
        if not self._stopped:
            self._stop_reason = reason
        self._stopped = True
        self._engaged = False

    def clear(self) -> bool:
        if self._armed:
            return False
        self._stopped = False
        self._stop_reason = NO_REASON
        return True

    def on_target(
        self, positions: Sequence[float], now: float, names: Sequence[str] | None = None
    ) -> str:
        """Take a target; with ``names`` its positions are matched to the arm's joints by name.

        Returns why the target was rejected, or "" if it was taken.
        """
        values, problem = self._read(positions, names)
        if values is None:
            self._invalid_target_at = now  # ignored: the last valid target stands and ages
            return problem
        self._target = values
        self._target_at = now
        self._invalid_target_at = None
        return ""

    def on_measured(
        self, positions: Sequence[float], now: float, names: Sequence[str] | None = None
    ) -> str:
        """Take a measurement; with ``names`` its positions are matched by name.

        Returns why the measurement was rejected, or "" if it was taken. A rejected
        measurement stops an armed gate.
        """
        values, problem = self._read(positions, names)
        self._measured_problem = problem
        if values is None:
            self._measured = None
            self._measured_at = None
            if self._armed and not self._stopped:
                self.stop(FEEDBACK_INVALID)
            return problem
        self._measured = values
        self._measured_at = now
        return ""

    def on_deadman(self, pressed: bool, now: float) -> None:
        self._deadman_pressed = bool(pressed)
        self._deadman_at = now
        if not pressed:
            self._needs_release = False

    def tick(self, now: float) -> GateOutput:
        previous_tick, self._last_tick = self._last_tick, now
        if not self._armed:
            if self._stopped:
                return GateOutput(None, GateState.STOPPED, self._stop_reason)
            return GateOutput(None, GateState.DISARMED, NO_REASON)
        if not self._stopped and not self._fresh(self._measured_at, now):
            # If the gate itself was not ticked for that long, the pause was its own.
            late = previous_tick is not None and now - previous_tick > self._timeout_s
            self.stop(GATE_TICK_LATE if late else FEEDBACK_STALE)
        if self._stopped:
            return GateOutput(self._last_command, GateState.STOPPED, self._stop_reason)

        deadman_fresh = self._fresh(self._deadman_at, now)
        target_fresh = self._fresh(self._target_at, now)
        if not (deadman_fresh and target_fresh):
            self._needs_release = True
        pressed = deadman_fresh and self._deadman_pressed
        if not (pressed and target_fresh and not self._needs_release):
            self._engaged = False
            reason = self._hold_reason(now, deadman_fresh, target_fresh)
            return GateOutput(self._last_command, GateState.HOLDING, reason)

        if self._engaged:
            bounded = self._bounded_target()
            self._note_held_back(bounded, now)
            command = self._limiter.step(bounded, now - previous_tick)
        else:
            self._limiter.reset(self._measured)
            command = self._limiter.command
            self._engaged = True
            self._engaged_since_arming = True
            self._held_back_at = [None] * self._joints
        self._last_command = command
        waiting = tuple(
            name
            for name, at in zip(self._joint_names, self._held_back_at)
            if at is not None and now - at < WAITING_MIN_S
        )
        if waiting:
            reason = WAITING_FOR_THE_ARM.format(joints=", ".join(waiting))
            return GateOutput(command, GateState.CATCHING_UP, reason)
        following = all(
            abs(want - sent) <= self._follow_tolerance for want, sent in zip(self._target, command)
        )
        state = GateState.FOLLOWING if following else GateState.CATCHING_UP
        return GateOutput(command, state, NO_REASON)

    def _bounded_target(self) -> tuple[float, ...]:
        """The leader's target with motion refused, on each bounded joint, that would take
        the command further than ``max_lead`` from the newest measurement.

        Like a joint limit, the bound never moves the command toward the measurement on
        its own: a command already further away than ``max_lead`` may stay where it is,
        so a wrong or sagging measurement cannot move the arm.
        """
        return tuple(
            want
            if lead is None
            else min(max(want, min(measured - lead, sent)), max(measured + lead, sent))
            for want, measured, sent, lead in zip(
                self._target, self._measured, self._limiter.command, self._max_lead
            )
        )

    def _note_held_back(self, bounded: Sequence[float], now: float) -> None:
        """Record which joints the bound is holding back at ``now``.

        A joint is held back when its bounded goal differs from the leader's and the speed
        the limiter may use toward it is below the speed it may use toward the leader's
        goal (both after the joint limits; equal goals there give equal speeds). This
        depends on the gate's state, not on one tick's arithmetic, so it holds steady
        through measurement noise, slow feedback and ticks that run no piece.
        """
        free = self._limiter.speeds_toward(self._target)
        allowed = self._limiter.speeds_toward(bounded)
        for i, (want, goal, f, b) in enumerate(zip(self._target, bounded, free, allowed)):
            if goal != want and b < f:
                self._held_back_at[i] = now

    def _hold_reason(self, now: float, deadman_fresh: bool, target_fresh: bool) -> str:
        """What is actually blocking the armed gate from following, most specific first.

        A bad target is named only when it is why no valid target is fresh; while a valid
        target is still fresh the bad one is ignored and the deadman's reason is reported.
        """
        if not deadman_fresh:
            return DEADMAN_STALE
        if not target_fresh:
            return TARGET_INVALID if self._fresh(self._invalid_target_at, now) else TARGET_STALE
        if self._deadman_pressed:
            return RELEASE_DEADMAN_FIRST
        return DEADMAN_RELEASED if self._engaged_since_arming else WAITING_FOR_DEADMAN

    def _fresh(self, received_at: float | None, now: float) -> bool:
        return received_at is not None and now - received_at <= self._timeout_s

    def _read(
        self, positions: Sequence[float], names: Sequence[str] | None
    ) -> tuple[tuple[float, ...] | None, str]:
        """The positions as floats in the arm's joint order, or None and why not.

        Without ``names`` the positions are taken to be in the arm's joint order already.
        """
        if names is not None:
            positions, problem = match_positions(names, positions, self._joint_names)
            if positions is None:
                return None, problem
        try:
            values = tuple(float(x) for x in positions)
        except (TypeError, ValueError):
            return None, "its positions are not numbers"
        if len(values) != self._joints:
            return None, f"it has {len(values)} positions for {self._joints} joints"
        for name, value in zip(self._joint_names, values):
            if not math.isfinite(value):
                return None, f"{name} is not finite ({value})"
        return values, ""
