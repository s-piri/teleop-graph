"""Speed, acceleration and joint-limit shaping of the command sent to the arm.

ROS-free. The limiter never pulls an arm inward on its own: a joint that starts
outside a limit may move toward the inside, but is refused motion further out.
"""

import math
from collections.abc import Sequence

MAX_DT_S = 0.05  # a late tick is treated as this long, so it cannot cause a jump


class JointLimiter:
    def __init__(
        self,
        lower: Sequence[float],
        upper: Sequence[float],
        max_speed: Sequence[float],
        max_accel: Sequence[float],
    ) -> None:
        n = len(lower)
        if not (len(upper) == len(max_speed) == len(max_accel) == n):
            raise ValueError("lower, upper, max_speed and max_accel must have equal length")
        self._lower = tuple(float(x) for x in lower)
        self._upper = tuple(float(x) for x in upper)
        self._max_speed = tuple(float(x) for x in max_speed)
        self._max_accel = tuple(float(x) for x in max_accel)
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

    def step(self, target: Sequence[float], dt: float) -> tuple[float, ...]:
        """Advance the command toward the target by one tick and return it."""
        goals = self._checked(target, "target")
        if not math.isfinite(dt):
            raise ValueError("dt must be finite")
        if dt <= 0.0:
            return self.command
        dt = min(dt, MAX_DT_S)
        for i, want in enumerate(goals):
            cmd = self._cmd[i]
            v = self._vel[i]
            accel = self._max_accel[i]
            lo = min(self._lower[i], cmd)
            hi = max(self._upper[i], cmd)  # limits never pull inward
            goal = min(max(want, lo), hi)
            err = goal - cmd
            k = 0.5 * accel * dt
            # discrete-time braking speed: after moving v*dt there is still room to stop
            v_want = math.copysign(
                min(self._max_speed[i], -k + math.sqrt(k * k + 2.0 * accel * abs(err))), err
            )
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
        return self.command

    def _checked(self, values: Sequence[float], what: str) -> list[float]:
        out = [float(x) for x in values]
        if len(out) != len(self._cmd):
            raise ValueError(f"{what} has {len(out)} entries, expected {len(self._cmd)}")
        if not all(math.isfinite(x) for x in out):
            raise ValueError(f"{what} must be finite")
        return out
