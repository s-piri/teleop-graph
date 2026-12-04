"""Read JointState topics from a rosbag2 with the pure-Python rosbags library."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader


@dataclass(frozen=True)
class JointSeries:
    stamps_s: np.ndarray
    names: tuple[str, ...]
    positions: np.ndarray


def read_joint_topic(bag_path: str | Path, topic: str) -> JointSeries:
    """Header stamps, joint names and positions of one JointState topic, in bag order."""
    stamps: list[float] = []
    rows: list[list[float]] = []
    names: tuple[str, ...] | None = None
    with AnyReader([Path(bag_path)]) as reader:
        connections = [c for c in reader.connections if c.topic == topic]
        if not connections:
            raise ValueError(f"topic {topic} is not in the bag")
        for connection, _, raw in reader.messages(connections=connections):
            msg = reader.deserialize(raw, connection.msgtype)
            these = tuple(msg.name)
            if names is None:
                names = these
            elif these != names:
                raise ValueError(f"joint names change within {topic}: {names} then {these}")
            stamps.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
            rows.append([float(p) for p in msg.position])
    if names is None:
        raise ValueError(f"topic {topic} has no messages")
    return JointSeries(
        stamps_s=np.asarray(stamps, dtype=float), names=names, positions=np.asarray(rows, float)
    )
