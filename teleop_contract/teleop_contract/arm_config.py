"""Per-arm configuration and matching joint values by name. Imports no ROS."""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import yaml

_VECTOR_FIELDS = ("lower", "upper", "max_speed", "max_accel")


@dataclass(frozen=True)
class ArmConfig:
    name: str
    joint_names: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    max_speed: tuple[float, ...]
    max_accel: tuple[float, ...]
    max_lead: tuple[float | None, ...]


def packaged_config_path(arm: str) -> Path:
    return Path(str(resources.files("teleop_contract") / "config" / f"{arm}.yaml"))


def _vector(data: dict, field: str, count: int, *, nullable: bool = False) -> tuple:
    """The field's list of numbers; with ``nullable``, null entries are kept as None."""
    raw = data.get(field)
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{field}: missing or not a list")
    if len(raw) != count:
        raise ValueError(f"{field}: expected {count} values, got {len(raw)}")
    values = []
    for item in raw:
        if item is None and nullable:
            values.append(None)
            continue
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{field}: {item!r} is not a number")
        if not math.isfinite(item):
            raise ValueError(f"{field}: {item!r} is not finite")
        values.append(float(item))
    return tuple(values)


def load_arm_config(path: str | Path) -> ArmConfig:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("config: expected a mapping at the top level")

    name = data.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("name: missing or not a non-empty string")

    names = data.get("joint_names")
    if not isinstance(names, (list, tuple)) or not names:
        raise ValueError("joint_names: missing or not a non-empty list")
    if not all(isinstance(n, str) and n for n in names):
        raise ValueError("joint_names: every entry must be a non-empty string")
    if len(set(names)) != len(names):
        raise ValueError("joint_names: names must be unique")
    count = len(names)

    vectors = {field: _vector(data, field, count) for field in _VECTOR_FIELDS}
    for field in ("max_speed", "max_accel"):
        if any(v <= 0.0 for v in vectors[field]):
            raise ValueError(f"{field}: every value must be positive")
    for low, high in zip(vectors["lower"], vectors["upper"]):
        if not low < high:
            raise ValueError("lower: every lower limit must be below its upper limit")
    max_lead = _vector(data, "max_lead", count, nullable=True)
    if any(lead is not None and lead <= 0.0 for lead in max_lead):
        raise ValueError("max_lead: every value must be positive, or null for no bound")

    return ArmConfig(name=name, joint_names=tuple(names), max_lead=max_lead, **vectors)


def match_positions(
    names: Sequence[str], positions: Sequence[float], wanted: Sequence[str]
) -> tuple[tuple[float, ...] | None, str]:
    """Positions in the order of ``wanted``, matched by name, and why not if they cannot be.

    Returns ``(positions, "")``, or ``(None, problem)`` when the message is unusable:
    lengths differ, a name repeats, or a wanted joint is absent. The problem is a short
    sentence about the message, such as ``"it lacks joint7"``. Extra names are ignored.
    """
    if len(names) != len(positions):
        return None, f"it has {len(positions)} positions for {len(names)} names"
    repeated = [name for name, count in Counter(names).items() if count > 1]
    if repeated:
        return None, f"it names {repeated[0]} more than once"
    by_name = dict(zip(names, positions))
    missing = [joint for joint in wanted if joint not in by_name]
    if missing:
        return None, f"it lacks {', '.join(missing)}"
    return tuple(by_name[joint] for joint in wanted), ""


def order_positions(
    names: Sequence[str], positions: Sequence[float], wanted: Sequence[str]
) -> tuple[float, ...] | None:
    """Return positions in the order of ``wanted``, matched by name.

    Returns None if the message is unusable: lengths differ, a name repeats, or a
    wanted joint is absent. Extra names are ignored.
    """
    return match_positions(names, positions, wanted)[0]
