"""The fake leader as a ROS 2 node: publishes a scripted target and deadman.

A thin wrapper around ``teleop_fakes.scripts.from_spec``. The script's time starts
when the node starts.
"""

import json
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from teleop_contract.arm_config import load_arm_config, packaged_config_path
from teleop_contract.names import DEADMAN_TOPIC, TARGET_TOPIC

from teleop_fakes.scripts import from_spec


class FakeLeaderNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("fake_leader", **kwargs)
        config_path = self.declare_parameter("arm_config", str(packaged_config_path("nero"))).value
        self._config = load_arm_config(config_path)
        joints = len(self._config.joint_names)
        rate_hz = self.declare_parameter("rate_hz", 100.0).value
        script = self.declare_parameter("script", '{"kind": "hold"}').value
        base = self.declare_parameter("base_positions", [0.0] * joints).value
        if len(base) != joints:
            raise ValueError(f"base_positions has {len(base)} values, expected {joints}")
        self._sample = from_spec(json.loads(script), base)
        self._started_at = time.monotonic()

        self._target_out = self.create_publisher(JointState, TARGET_TOPIC, 1)
        self._deadman_out = self.create_publisher(Bool, DEADMAN_TOPIC, 1)
        self.create_timer(1.0 / rate_hz, self._on_tick)

    def _on_tick(self) -> None:
        sample = self._sample(time.monotonic() - self._started_at)
        target = JointState()
        target.header.stamp = self.get_clock().now().to_msg()
        target.name = list(self._config.joint_names)
        target.position = list(sample.positions)
        self._target_out.publish(target)
        self._deadman_out.publish(Bool(data=sample.deadman))


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    try:
        rclpy.spin(FakeLeaderNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C reaches a launched node twice: from the terminal and from launch
    finally:
        rclpy.try_shutdown()
