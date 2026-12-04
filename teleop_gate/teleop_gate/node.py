"""The gate as a ROS 2 node: a thin wrapper around ``teleop_gate.gate.Gate``.

The gate is fed ``time.monotonic()`` at every callback and tick; message stamps are
for analysis only. A command is published only from the tick.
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
from teleop_contract.arm_config import load_arm_config, order_positions, packaged_config_path
from teleop_contract.names import (
    COMMAND_TOPIC,
    DEADMAN_TOPIC,
    GATE_STATE_TOPIC,
    MEASURED_TOPIC,
    TARGET_TOPIC,
)

from teleop_gate.gate import Gate, GateOutput, GateState

STATE_PERIOD_S = 0.1  # gate/state is also published on every change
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
        self.create_service(Trigger, "gate/arm", self._on_arm)
        self.create_service(Trigger, "gate/disarm", self._on_disarm)
        self.create_service(Trigger, "gate/stop", self._on_stop)
        self.create_service(Trigger, "gate/clear", self._on_clear)
        self.create_timer(period_s, self._on_tick)

    def _ordered(self, message: JointState) -> tuple[float, ...]:
        """The positions in the config's joint order, or () if they cannot be matched by name.

        The gate treats () as an invalid message, so it is never dropped silently.
        """
        ordered = order_positions(message.name, message.position, self._config.joint_names)
        return () if ordered is None else ordered

    def _on_target(self, message: JointState) -> None:
        self._gate.on_target(self._ordered(message), time.monotonic())

    def _on_measured(self, message: JointState) -> None:
        self._gate.on_measured(self._ordered(message), time.monotonic())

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
        if state != self._published_state or now - self._state_published_at >= STATE_PERIOD_S:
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

    def _answer(self, response: Trigger.Response, success: bool, now: float) -> Trigger.Response:
        """Fill in the response: ``message`` is the state the gate is in after the call.

        The state is read from a copy of the gate ticked at the call's own ``now``, so
        the real gate's tick and command are untouched and the answer cannot disagree
        with ``success`` across a staleness boundary.
        """
        response.success = success
        response.message = copy.deepcopy(self._gate).tick(now).state.value
        return response

    def _on_arm(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        now = time.monotonic()
        return self._answer(response, self._gate.arm(now), now)

    def _on_disarm(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        now = time.monotonic()
        self._gate.disarm()
        return self._answer(response, True, now)

    def _on_stop(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        now = time.monotonic()
        self._gate.stop(OPERATOR_STOP)
        return self._answer(response, True, now)

    def _on_clear(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        now = time.monotonic()
        return self._answer(response, self._gate.clear(), now)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    try:
        rclpy.spin(GateNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C reaches a launched node twice: from the terminal and from launch
    finally:
        rclpy.try_shutdown()
