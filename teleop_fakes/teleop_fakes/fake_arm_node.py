"""The fake arm as a ROS 2 node: a thin wrapper around ``teleop_fakes.arm_model.LaggingArm``.

It reports its position at its own rate whether or not a command has arrived, as a
real arm does.
"""

import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from teleop_contract.arm_config import load_arm_config, order_positions, packaged_config_path
from teleop_contract.names import COMMAND_TOPIC, MEASURED_TOPIC

from teleop_fakes.arm_model import LaggingArm


class FakeArmNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("fake_arm", **kwargs)
        config_path = self.declare_parameter("arm_config", str(packaged_config_path("nero"))).value
        self._config = load_arm_config(config_path)
        joints = len(self._config.joint_names)
        rate_hz = self.declare_parameter("rate_hz", 200.0).value
        time_constant_s = self.declare_parameter("time_constant_s", 0.08).value
        initial = self.declare_parameter("initial_positions", [0.0] * joints).value
        if len(initial) != joints:
            raise ValueError(f"initial_positions has {len(initial)} values, expected {joints}")
        self._arm = LaggingArm(initial, time_constant_s=time_constant_s)
        self._command: tuple[float, ...] | None = None
        self._stepped_at = time.monotonic()

        self.create_subscription(JointState, COMMAND_TOPIC, self._on_command, 1)
        self._measured_out = self.create_publisher(JointState, MEASURED_TOPIC, 10)
        self.create_timer(1.0 / rate_hz, self._on_tick)

    def _on_command(self, message: JointState) -> None:
        ordered = order_positions(message.name, message.position, self._config.joint_names)
        if ordered is None:
            self.get_logger().warning(
                "ignoring a command whose joint names do not match the config",
                throttle_duration_sec=1.0,
            )
            return
        self._command = ordered

    def _on_tick(self) -> None:
        now = time.monotonic()
        positions = self._arm.step(self._command, now - self._stepped_at)
        self._stepped_at = now
        measured = JointState()
        measured.header.stamp = self.get_clock().now().to_msg()
        measured.name = list(self._config.joint_names)
        measured.position = list(positions)
        self._measured_out.publish(measured)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    try:
        rclpy.spin(FakeArmNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C reaches a launched node twice: from the terminal and from launch
    finally:
        rclpy.try_shutdown()
