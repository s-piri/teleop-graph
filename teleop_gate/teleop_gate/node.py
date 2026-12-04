"""The gate as a ROS 2 node: a thin wrapper around ``teleop_gate.gate.Gate``.

The gate is fed ``time.monotonic()`` at every callback and tick; message stamps are
for analysis only. A command is published only from the tick. The node logs each
change of state or reason once, and rejected messages at most once every two seconds.
"""

import copy
import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from teleop_contract.arm_config import load_arm_config, packaged_config_path
from teleop_contract.names import (
    ARM_SERVICE,
    CLEAR_SERVICE,
    COMMAND_TOPIC,
    DEADMAN_TOPIC,
    DISARM_SERVICE,
    GATE_STATE_TOPIC,
    MEASURED_TOPIC,
    STOP_SERVICE,
    TARGET_TOPIC,
)

from teleop_gate.gate import DISARM_BEFORE_CLEAR, Gate, GateOutput, GateState

STATE_PERIOD_S = 0.1  # gate/state is also published on every change
REJECTED_LOG_PERIOD_S = 2.0
OPERATOR_STOP = "operator stop"


class GateNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("gate", **kwargs)
        config_path = self.declare_parameter("arm_config", str(packaged_config_path("nero"))).value
        rate_hz = self.declare_parameter("rate_hz", 200.0).value
        period_s = 1.0 / rate_hz  # the timer's period is also the limiter's piece
        self._config = load_arm_config(config_path)
        self._gate = Gate(self._config, period_s=period_s)
        self._published_state: tuple[GateState, str] | None = None
        self._state_published_at = 0.0

        # Depth 1 for target, deadman, feedback and command: only the newest message is
        # kept, so an old one is never delivered late and judged fresh on receipt.
        self.create_subscription(JointState, TARGET_TOPIC, self._on_target, 1)
        self.create_subscription(Bool, DEADMAN_TOPIC, self._on_deadman, 1)
        self.create_subscription(JointState, MEASURED_TOPIC, self._on_measured, 1)
        self._command_out = self.create_publisher(JointState, COMMAND_TOPIC, 1)
        self._state_out = self.create_publisher(DiagnosticArray, GATE_STATE_TOPIC, 10)
        self.create_service(Trigger, ARM_SERVICE, self._on_arm)
        self.create_service(Trigger, DISARM_SERVICE, self._on_disarm)
        self.create_service(Trigger, STOP_SERVICE, self._on_stop)
        self.create_service(Trigger, CLEAR_SERVICE, self._on_clear)
        self.create_timer(period_s, self._on_tick)

    def _on_target(self, message: JointState) -> None:
        problem = self._gate.on_target(message.position, time.monotonic(), names=message.name)
        if problem:
            self.get_logger().warning(
                f"ignored a target on {TARGET_TOPIC}: {problem}",
                throttle_duration_sec=REJECTED_LOG_PERIOD_S,
            )

    def _on_measured(self, message: JointState) -> None:
        problem = self._gate.on_measured(message.position, time.monotonic(), names=message.name)
        if problem:
            self.get_logger().warning(
                f"rejected a measurement on {MEASURED_TOPIC}: {problem}",
                throttle_duration_sec=REJECTED_LOG_PERIOD_S,
            )

    def _on_deadman(self, message: Bool) -> None:
        self._gate.on_deadman(message.data, time.monotonic())

    def _on_tick(self) -> None:
        now = time.monotonic()
        output = self._gate.tick(now)
        if output.command is not None:
            command = JointState()
            command.header.stamp = self.get_clock().now().to_msg()
            command.name = list(self._config.joint_names)
            command.position = list(output.command)
            self._command_out.publish(command)
        state = (output.state, output.reason)
        changed = state != self._published_state
        if changed:  # rclpy needs one call site per severity
            if output.state is GateState.STOPPED:
                self.get_logger().warning(f"gate {output.describe()}")
            else:
                self.get_logger().info(f"gate {output.describe()}")
        if changed or now - self._state_published_at >= STATE_PERIOD_S:
            self._publish_state(output)
            self._published_state = state
            self._state_published_at = now

    def _publish_state(self, output: GateOutput) -> None:
        status = DiagnosticStatus()
        status.level = (
            DiagnosticStatus.ERROR if output.state is GateState.STOPPED else DiagnosticStatus.OK
        )
        status.name = "gate"
        status.message = output.state.value
        status.values = [KeyValue(key="reason", value=output.reason)]
        array = DiagnosticArray()
        array.header.stamp = self.get_clock().now().to_msg()
        array.status = [status]
        self._state_out.publish(array)

    def _state_after(self, now: float) -> str:
        """The state the gate is in after a call, as one line.

        It is read from a copy of the gate ticked at the call's own ``now``, so the real
        gate's tick and command are untouched and the answer cannot disagree with the
        call's success across a staleness boundary.
        """
        return copy.deepcopy(self._gate).tick(now).describe()

    @staticmethod
    def _answer(response: Trigger.Response, success: bool, message: str) -> Trigger.Response:
        response.success = success
        response.message = message
        return response

    def _on_arm(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        now = time.monotonic()
        if self._gate.arm(now):
            return self._answer(response, True, self._state_after(now))
        return self._answer(response, False, self._gate.arm_refusal(now))

    def _on_disarm(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        now = time.monotonic()
        self._gate.disarm()
        return self._answer(response, True, self._state_after(now))

    def _on_stop(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        now = time.monotonic()
        self._gate.stop(OPERATOR_STOP)
        return self._answer(response, True, self._state_after(now))

    def _on_clear(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        now = time.monotonic()
        if self._gate.clear():
            return self._answer(response, True, self._state_after(now))
        return self._answer(response, False, DISARM_BEFORE_CLEAR)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    try:
        rclpy.spin(GateNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C reaches a launched node twice: from the terminal and from launch
    finally:
        rclpy.try_shutdown()
