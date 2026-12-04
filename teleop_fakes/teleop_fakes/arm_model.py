"""A ROS-free arm that follows its command with a first-order lag."""

import math
from collections.abc import Iterable, Sequence


class LaggingArm:
    """Each joint moves toward its command like a first-order lag.

    A stalled joint never moves, whatever it is commanded, which models a
    gripper holding an object or a jammed joint. With ``max_speed`` (rad/s) no
    joint moves toward its command faster than that, which models an arm whose
    own firmware is slower than the gate's limits.
    """

    def __init__(
        self,
        initial: Sequence[float],
        *,
        time_constant_s: float = 0.08,
        stalled: Iterable[int] = (),
        max_speed: float | None = None,
    ) -> None:
        if time_constant_s <= 0.0:
            raise ValueError("time_constant_s must be positive")
        if max_speed is not None and not max_speed > 0.0:
            raise ValueError("max_speed must be positive")
        self._positions = [float(value) for value in initial]
        self._time_constant_s = float(time_constant_s)
        self._max_speed = None if max_speed is None else float(max_speed)
        self._stalled = frozenset(stalled)
        for index in self._stalled:
            if not 0 <= index < len(self._positions):
                raise ValueError(f"stalled joint index {index} is out of range")

    @property
    def positions(self) -> tuple[float, ...]:
        return tuple(self._positions)

    def step(self, command: Sequence[float] | None, dt: float) -> tuple[float, ...]:
        """Advance by dt seconds toward command and return the new positions."""
        if command is not None and len(command) != len(self._positions):
            raise ValueError(
                f"command has {len(command)} entries, the arm has {len(self._positions)}"
            )
        if command is None or dt <= 0.0:
            return self.positions
        fraction = 1.0 - math.exp(-dt / self._time_constant_s)
        for index, target in enumerate(command):
            if index in self._stalled:
                continue
            move = (target - self._positions[index]) * fraction
            if self._max_speed is not None:
                most = self._max_speed * dt
                move = min(max(move, -most), most)
            self._positions[index] += move
        return self.positions
