"""A ROS-free arm that follows its command with a first-order lag."""

import math
from collections.abc import Iterable, Sequence


class LaggingArm:
    """Each joint moves toward its command like a first-order lag.

    A stalled joint never moves, whatever it is commanded, which models a
    gripper holding an object or a jammed joint.
    """

    def __init__(
        self,
        initial: Sequence[float],
        *,
        time_constant_s: float = 0.08,
        stalled: Iterable[int] = (),
    ) -> None:
        if time_constant_s <= 0.0:
            raise ValueError("time_constant_s must be positive")
        self._positions = [float(value) for value in initial]
        self._time_constant_s = float(time_constant_s)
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
            if index not in self._stalled:
                self._positions[index] += (target - self._positions[index]) * fraction
        return self.positions
