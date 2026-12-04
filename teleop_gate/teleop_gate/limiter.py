"""Speed, acceleration and joint-limit shaping of the command sent to the arm.

ROS-free. The limiter never pulls an arm inward on its own: a joint that starts
outside a limit may move toward the inside, but is refused motion further out.

The command moves in whole pieces of a fixed nominal period, and the time a tick
leaves over is carried to the next one. Uneven ticks can therefore delay the
command but cannot bend it: the braking law always plans for a piece of the
length it is given, so a late tick cannot carry the command past its goal.
"""

import math
from collections.abc import Sequence

MAX_DT_S = 0.05  # the most time one tick may run, carry included, so a late tick cannot jump
# A tick within this fraction of a period short of whole periods still runs them: tick
# lengths are differences of float clock readings, good only to about 1e-11 s after a
# day of uptime, and 15 ms / 5 ms is 2.9999999999999996 in floating point.
FLOOR_GUARD = 1e-6


class JointLimiter:
    def __init__(
        self,
        lower: Sequence[float],
        upper: Sequence[float],
        max_speed: Sequence[float],
        max_accel: Sequence[float],
        *,
        period_s: float = 0.005,
    ) -> None:
        n = len(lower)
        if not (len(upper) == len(max_speed) == len(max_accel) == n):
            raise ValueError("lower, upper, max_speed and max_accel must have equal length")
        if not (math.isfinite(period_s) and 0.0 < period_s <= MAX_DT_S):
            raise ValueError(f"period_s must be positive and at most MAX_DT_S ({MAX_DT_S} s)")
        self._lower = tuple(float(x) for x in lower)
        self._upper = tuple(float(x) for x in upper)
        self._max_speed = tuple(float(x) for x in max_speed)
        self._max_accel = tuple(float(x) for x in max_accel)
        self._period_s = float(period_s)
        self._carry_s = 0.0  # tick time not yet run as a piece; stays within one period
        self._cmd = [0.0] * n
        self._vel = [0.0] * n

    @property
    def command(self) -> tuple[float, ...]:
        return tuple(self._cmd)

    def reset(self, positions: Sequence[float]) -> None:
        """Set the command exactly to the given positions with zero velocity."""
        values = self._checked(positions, "positions")
        self._cmd = values
        self._vel = [0.0] * len(values)
        self._carry_s = 0.0

    def step(self, target: Sequence[float], dt: float) -> tuple[float, ...]:
        """Advance the command toward the target by a tick of ``dt`` seconds and return it.

        Normally one piece of the nominal period runs per tick. A tick that brings the
        time owed to two whole periods runs two pieces, one that leaves nothing owed runs
        none. The time owed, carry included, is capped at ``MAX_DT_S``, so no tick runs
        more than ``MAX_DT_S`` worth of pieces whatever the period.
        """
        goals = self._checked(target, "target")
        if not math.isfinite(dt):
            raise ValueError("dt must be finite")
        if dt <= 0.0:
            return self.command
        owed = min(self._carry_s + dt, MAX_DT_S)
        guard = FLOOR_GUARD * self._period_s
        pieces = 0 if owed <= 0.0 else max(1, int((owed + guard) // self._period_s))
        self._carry_s = owed - pieces * self._period_s
        for _ in range(pieces):
            self._piece(goals)
        return self.command

    def speeds_toward(self, target: Sequence[float]) -> tuple[float, ...]:
        """The speed each joint may use toward the target from where its command is now.

        Read-only. It is the braking speed for the distance to the target after the joint
        limits, capped at the joint's ``max_speed``: what the next piece aims for before
        the acceleration limit. A nearer goal never allows a higher speed.
        """
        goals = self._checked(target, "target")
        speeds = []
        for i, want in enumerate(goals):
            cmd = self._cmd[i]
            goal = min(max(want, min(self._lower[i], cmd)), max(self._upper[i], cmd))
            speeds.append(self._braking_speed(i, goal - cmd))
        return tuple(speeds)

    def _braking_speed(self, i: int, err: float) -> float:
        """Discrete-time braking speed for a distance ``err``, capped at the speed limit:
        after moving v*dt there is still room to stop."""
        accel = self._max_accel[i]
        k = 0.5 * accel * self._period_s
        return min(self._max_speed[i], -k + math.sqrt(k * k + 2.0 * accel * abs(err)))

    def _piece(self, goals: list[float]) -> None:
        """Advance every joint by one nominal period."""
        dt = self._period_s
        for i, want in enumerate(goals):
            cmd = self._cmd[i]
            v = self._vel[i]
            accel = self._max_accel[i]
            lo = min(self._lower[i], cmd)
            hi = max(self._upper[i], cmd)  # limits never pull inward
            goal = min(max(want, lo), hi)
            err = goal - cmd
            v_want = math.copysign(self._braking_speed(i, err), err)
            v += min(max(v_want - v, -accel * dt), accel * dt)
            moved = v * dt
            if v * err > 0.0 and abs(moved) >= abs(err) and abs(v) <= accel * dt:
                cmd, v = goal, 0.0  # slow final approach: land exactly on the goal
            else:
                cmd += moved
                if cmd > hi:
                    cmd, v = hi, 0.0  # a position limit wins over the acceleration limit
                elif cmd < lo:
                    cmd, v = lo, 0.0
            self._cmd[i] = cmd
            self._vel[i] = v

    def _checked(self, values: Sequence[float], what: str) -> list[float]:
        out = [float(x) for x in values]
        if len(out) != len(self._cmd):
            raise ValueError(f"{what} has {len(out)} entries, expected {len(self._cmd)}")
        if not all(math.isfinite(x) for x in out):
            raise ValueError(f"{what} must be finite")
        return out
