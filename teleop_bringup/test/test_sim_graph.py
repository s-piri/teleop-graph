"""The fake leader, the gate and the fake arm running together as a ROS 2 graph.

Wall-clock tests. Each starts the nodes in this process together with a probe node
that records every message on the five topics, calls the gate's services like an
operator, and in two tests stands in for the arm. Times are seconds since the graph
started, which is also when the fake leader's script began.
"""

import json
import os
import threading
import time
from functools import partial

import pytest
from teleop_contract.arm_config import load_arm_config, order_positions, packaged_config_path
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

if os.environ.get("TELEOP_REQUIRE_ROS") == "1":
    import rclpy
else:
    rclpy = pytest.importorskip("rclpy")

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from teleop_fakes.fake_arm_node import FakeArmNode
from teleop_fakes.fake_leader_node import FakeLeaderNode
from teleop_gate.gate import DISARM_BEFORE_CLEAR, MEASUREMENT_REJECTED
from teleop_gate.node import GateNode

NAMESPACE = "nero"
CONFIG = load_arm_config(packaged_config_path(NAMESPACE))
NAMES = CONFIG.joint_names
STEP = {"kind": "step", "joint": 0, "size": 0.4, "at_s": 2.0}
SPEED_LIMIT = CONFIG.max_speed[0]  # joint1, rad/s
TOPICS = {
    TARGET_TOPIC: JointState,
    DEADMAN_TOPIC: Bool,
    COMMAND_TOPIC: JointState,
    GATE_STATE_TOPIC: DiagnosticArray,
    MEASURED_TOPIC: JointState,
}


class Probe(Node):
    """Records every message on the five topics with its receipt time, and plays the operator.

    While ``feedback`` is a ``(names, positions)`` pair it is published as the arm's
    measurement at 100 Hz.
    """

    def __init__(self, context: "rclpy.Context") -> None:
        super().__init__("probe", namespace=NAMESPACE, context=context)
        self._lock = threading.Lock()
        self._heard: dict[str, list] = {topic: [] for topic in TOPICS}
        for topic, message_type in TOPICS.items():
            self.create_subscription(message_type, topic, partial(self._record, topic), 1000)
        self.feedback: tuple | None = None
        self._feedback_out = self.create_publisher(JointState, MEASURED_TOPIC, 1)
        self.create_timer(0.01, self._publish_feedback)
        self._triggers = {
            name: self.create_client(Trigger, name)
            for name in (ARM_SERVICE, DISARM_SERVICE, STOP_SERVICE, CLEAR_SERVICE)
        }

    def _record(self, topic: str, message) -> None:
        with self._lock:
            self._heard[topic].append((time.monotonic(), message))

    def heard(self, topic: str) -> list:
        with self._lock:
            return list(self._heard[topic])

    def _publish_feedback(self) -> None:
        feedback = self.feedback
        if feedback is None:
            return
        names, positions = feedback
        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.name = list(names)
        message.position = [float(value) for value in positions]
        self._feedback_out.publish(message)

    def call(self, service: str, timeout_s: float = 2.0) -> Trigger.Response:
        client = self._triggers[service]
        assert client.wait_for_service(timeout_sec=timeout_s), f"{service} is not offered"
        future = client.call_async(Trigger.Request())
        deadline = time.monotonic() + timeout_s
        while not future.done():
            assert time.monotonic() < deadline, f"{service} did not answer"
            time.sleep(0.005)
        return future.result()


class Graph:
    """The gate, the fake leader, optionally the fake arm, and the probe, all in one process.

    They are spun on one background thread by a single-threaded executor. Humble's
    MultiThreadedExecutor never joins its thread pool, so a callback queued at teardown
    can run after its node is destroyed; a single-threaded executor runs every callback
    inside ``spin_once``, so nothing is left running once the thread has stopped.
    """

    def __init__(self) -> None:
        self.context = rclpy.Context()
        rclpy.init(context=self.context)
        self._executor = SingleThreadedExecutor(context=self.context)
        self._nodes: list = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.started_at = time.monotonic()
        self.probe: Probe | None = None

    def start(self, script: dict, *, fake_arm: bool) -> None:
        common = {"namespace": NAMESPACE, "context": self.context}
        self.probe = Probe(self.context)
        self._nodes.append(self.probe)
        self._nodes.append(GateNode(**common))
        if fake_arm:
            self._nodes.append(FakeArmNode(**common))
        self.started_at = time.monotonic()
        script_parameter = Parameter("script", value=json.dumps(script))
        self._nodes.append(FakeLeaderNode(**common, parameter_overrides=[script_parameter]))
        for node in self._nodes:
            self._executor.add_node(node)
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self) -> None:
        # A callback that raises ends this thread; pytest reports the exception.
        while not self._stop.is_set():
            self._executor.spin_once(timeout_sec=0.05)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._executor.shutdown()
        for node in self._nodes:
            node.destroy_node()
        self.context.try_shutdown()

    def wait_until(self, t: float) -> None:
        delay = self.started_at + t - time.monotonic()
        if delay > 0.0:
            time.sleep(delay)

    def heard(self, topic: str) -> list:
        """``(seconds since start, message)`` for every message the probe received."""
        return [(at - self.started_at, message) for at, message in self.probe.heard(topic)]


@pytest.fixture
def start_graph():
    graphs = []

    def start(script: dict, *, fake_arm: bool = True) -> Graph:
        graph = Graph()
        graphs.append(graph)
        graph.start(script, fake_arm=fake_arm)
        return graph

    yield start
    for graph in graphs:
        graph.close()


def positions(message: JointState) -> tuple[float, ...]:
    ordered = order_positions(message.name, message.position, NAMES)
    assert ordered is not None, f"unusable joint message: {message}"
    return ordered


def stamp_s(message: JointState) -> float:
    return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9


def latest_state(graph: Graph) -> DiagnosticStatus:
    heard = graph.heard(GATE_STATE_TOPIC)
    assert heard, "no gate/state message was received"
    statuses = heard[-1][1].status
    assert len(statuses) == 1
    assert statuses[0].name == "gate"
    return statuses[0]


def reason(status: DiagnosticStatus) -> str:
    values = {pair.key: pair.value for pair in status.values}
    return values["reason"]


def fastest_speed(samples: list[tuple[float, float]], window_s: float) -> float:
    """The largest |dx|/dt between two samples at least ``window_s`` apart, nearest first."""
    fastest = 0.0
    later = 0
    for earlier, (t0, x0) in enumerate(samples):
        later = max(later, earlier + 1)
        while later < len(samples) and samples[later][0] - t0 < window_s:
            later += 1
        if later == len(samples):
            break
        t1, x1 = samples[later]
        fastest = max(fastest, abs(x1 - x0) / (t1 - t0))
    return fastest


def test_nothing_is_commanded_before_arming(start_graph):
    graph = start_graph({"kind": "hold"})
    graph.wait_until(1.5)

    # The graph was live: targets and feedback flowed and the scripted deadman pressed.
    assert graph.heard(TARGET_TOPIC)
    assert graph.heard(MEASURED_TOPIC)
    assert any(message.data for _, message in graph.heard(DEADMAN_TOPIC))
    assert graph.heard(COMMAND_TOPIC) == []
    status = latest_state(graph)
    assert (status.message, status.level) == ("disarmed", DiagnosticStatus.OK)


def test_the_arm_follows_a_scripted_step_within_the_speed_limit(start_graph):
    graph = start_graph(STEP)
    graph.wait_until(0.5)
    assert graph.probe.call(ARM_SERVICE).success
    graph.wait_until(6.0)

    joint1 = [(stamp_s(m), positions(m)[0]) for _, m in graph.heard(MEASURED_TOPIC)]
    assert joint1[-1][1] == pytest.approx(0.4, abs=0.03)
    assert fastest_speed(joint1, window_s=0.1) <= SPEED_LIMIT * 1.2
    assert latest_state(graph).message == "following"


def test_releasing_the_deadman_holds(start_graph):
    graph = start_graph({**STEP, "release_at_s": 3.0})
    graph.wait_until(0.5)
    assert graph.probe.call(ARM_SERVICE).success
    graph.wait_until(5.0)

    held = [positions(m)[0] for at, m in graph.heard(COMMAND_TOPIC) if at > 3.3]
    assert len(held) > 100  # the gate goes on sending the held command every tick
    assert len(set(held)) == 1
    assert 0.0 < held[0] < 0.4  # held part-way through the step, not at its end
    status = latest_state(graph)
    assert (status.message, reason(status)) == ("holding", "deadman released")


def test_reordered_joint_names_are_matched_by_name(start_graph):
    measured = (0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.05)  # in the config's joint order
    graph = start_graph({"kind": "hold"}, fake_arm=False)
    graph.probe.feedback = (NAMES[::-1], measured[::-1])
    graph.wait_until(0.5)
    assert graph.probe.call(ARM_SERVICE).success
    graph.wait_until(1.5)  # the leader presses the deadman at 1.0 s

    commands = graph.heard(COMMAND_TOPIC)
    assert commands, "the gate sent no command after the deadman was pressed"
    first = commands[0][1]
    assert tuple(first.name) == NAMES
    assert tuple(first.position) == measured


def test_a_missing_joint_in_feedback_stops_the_gate(start_graph):
    graph = start_graph({"kind": "hold"}, fake_arm=False)
    graph.probe.feedback = (NAMES, (0.0,) * len(NAMES))
    graph.wait_until(0.5)
    assert graph.probe.call(ARM_SERVICE).success
    graph.wait_until(0.8)
    assert latest_state(graph).message == "holding"  # armed, waiting for the deadman

    without_joint7 = tuple(name for name in NAMES if name != "joint7")
    graph.probe.feedback = (without_joint7, (0.0,) * len(without_joint7))
    graph.wait_until(1.3)

    status = latest_state(graph)
    assert (status.message, reason(status), status.level) == (
        "stopped",
        "feedback invalid",
        DiagnosticStatus.ERROR,
    )


def test_a_refused_arm_says_why(start_graph):
    graph = start_graph({"kind": "hold"}, fake_arm=False)
    without_joint7 = tuple(name for name in NAMES if name != "joint7")
    graph.probe.feedback = (without_joint7, (0.0,) * len(without_joint7))
    graph.wait_until(0.5)

    answer = graph.probe.call(ARM_SERVICE)
    assert not answer.success
    assert answer.message == MEASUREMENT_REJECTED.format(problem="it lacks joint7")


def test_the_operator_services_stop_disarm_and_clear(start_graph):
    graph = start_graph(STEP)  # the deadman is pressed at 1.0 s and the step comes at 2.0 s
    graph.wait_until(0.5)
    assert graph.probe.call(ARM_SERVICE).success
    graph.wait_until(2.5)
    assert latest_state(graph).message in ("catching up", "following")

    answer = graph.probe.call(STOP_SERVICE)
    stopped_at = time.monotonic() - graph.started_at
    assert (answer.success, answer.message) == (True, "stopped: operator stop")
    graph.wait_until(stopped_at + 1.0)
    status = latest_state(graph)
    assert (status.message, reason(status), status.level) == (
        "stopped",
        "operator stop",
        DiagnosticStatus.ERROR,
    )
    held = [positions(m) for at, m in graph.heard(COMMAND_TOPIC) if at > stopped_at + 0.1]
    assert len(held) > 100  # the stopped gate goes on sending the same command every tick
    assert len(set(held)) == 1

    answer = graph.probe.call(CLEAR_SERVICE)
    assert (answer.success, answer.message) == (False, DISARM_BEFORE_CLEAR)
    answer = graph.probe.call(DISARM_SERVICE)
    assert (answer.success, answer.message) == (True, "stopped: operator stop")
    answer = graph.probe.call(CLEAR_SERVICE)
    assert (answer.success, answer.message) == (True, "disarmed")
    graph.wait_until(stopped_at + 1.5)
    status = latest_state(graph)
    assert (status.message, reason(status), status.level) == ("disarmed", "", DiagnosticStatus.OK)
