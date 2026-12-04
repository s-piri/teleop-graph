"""Scripted leader-arm motions: a spec dictionary becomes a function of time."""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_COMMON_KEYS = ("press_at_s", "release_at_s")
_KIND_KEYS = {
    "hold": (),
    "sine": ("joint", "amplitude", "frequency_hz"),
    "step": ("joint", "size", "at_s"),
}


@dataclass(frozen=True)
class Sample:
    positions: tuple[float, ...]
    deadman: bool


def _number(spec: Mapping[str, Any], key: str) -> float:
    value = spec[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite, got {value!r}")
    return value


def _joint(spec: Mapping[str, Any], count: int) -> int:
    value = spec["joint"]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"joint must be an integer, got {value!r}")
    if not 0 <= value < count:
        raise ValueError(f"joint {value} is out of range for {count} joints")
    return value


def from_spec(spec: Mapping[str, Any], base: Sequence[float]) -> Callable[[float], Sample]:
    """Build ``f(t) -> Sample`` where ``t`` is seconds since the script began.

    The deadman is released before ``press_at_s`` (default 1.0) and from
    ``release_at_s`` (default never) on, so a gate sees a release then a press.
    """
    if "kind" not in spec:
        raise ValueError("kind is missing")
    kind = spec["kind"]
    if kind not in _KIND_KEYS:
        raise ValueError(f"kind {kind!r} is unknown; use one of {sorted(_KIND_KEYS)}")
    required = _KIND_KEYS[kind]
    for key in required:
        if key not in spec:
            raise ValueError(f"{key} is missing for kind {kind!r}")
    allowed = {"kind", *required, *_COMMON_KEYS}
    for key in spec:
        if key not in allowed:
            raise ValueError(f"{key} is not a key of kind {kind!r}")

    base_pose = tuple(float(value) for value in base)
    press_at = _number(spec, "press_at_s") if "press_at_s" in spec else 1.0
    release_at = None
    if "release_at_s" in spec:
        release_at = _number(spec, "release_at_s")
        if release_at <= press_at:
            raise ValueError("release_at_s must be later than press_at_s")

    def deadman(t: float) -> bool:
        return t >= press_at and (release_at is None or t < release_at)

    if kind == "hold":

        def pose(t: float) -> tuple[float, ...]:
            return base_pose

    elif kind == "sine":
        joint = _joint(spec, len(base_pose))
        amplitude = _number(spec, "amplitude")
        frequency = _number(spec, "frequency_hz")
        if frequency < 0.0:
            raise ValueError("frequency_hz must not be negative")

        def pose(t: float) -> tuple[float, ...]:
            moved = list(base_pose)
            moved[joint] += amplitude * math.sin(2.0 * math.pi * frequency * t)
            return tuple(moved)

    else:
        joint = _joint(spec, len(base_pose))
        size = _number(spec, "size")
        at_s = _number(spec, "at_s")

        def pose(t: float) -> tuple[float, ...]:
            if t < at_s:
                return base_pose
            moved = list(base_pose)
            moved[joint] += size
            return tuple(moved)

    def sample(t: float) -> Sample:
        t = max(0.0, float(t))
        return Sample(positions=pose(t), deadman=deadman(t))

    return sample
