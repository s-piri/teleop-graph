"""The simulated graph: fake leader, gate and fake arm in the arm's namespace.

    ros2 launch teleop_bringup sim.launch.py script:='<json>' record:=false

``script`` is the fake leader's script as JSON. With ``record:=true`` the five
topics are also recorded to ``bags/<timestamp>`` relative to the directory the
launch was started from.
"""

from datetime import datetime

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from teleop_contract.names import (
    COMMAND_TOPIC,
    DEADMAN_TOPIC,
    GATE_STATE_TOPIC,
    MEASURED_TOPIC,
    TARGET_TOPIC,
)

NAMESPACE = "nero"
RECORDED_TOPICS = (TARGET_TOPIC, DEADMAN_TOPIC, COMMAND_TOPIC, GATE_STATE_TOPIC, MEASURED_TOPIC)


def generate_launch_description() -> LaunchDescription:
    # value_type=str keeps the JSON a string instead of letting launch parse it as YAML.
    script = ParameterValue(LaunchConfiguration("script"), value_type=str)
    bag = "bags/" + datetime.now().strftime("%Y%m%d-%H%M%S")
    topics = [f"/{NAMESPACE}/{topic}" for topic in RECORDED_TOPICS]
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "script",
                default_value='{"kind": "hold"}',
                description="the fake leader's script, as JSON for teleop_fakes.scripts.from_spec",
            ),
            DeclareLaunchArgument(
                "record",
                default_value="false",
                description="also record the five topics to bags/<timestamp>",
            ),
            Node(
                package="teleop_fakes",
                executable="fake_leader_node",
                namespace=NAMESPACE,
                parameters=[{"script": script}],
                output="screen",
            ),
            Node(
                package="teleop_gate",
                executable="gate_node",
                namespace=NAMESPACE,
                output="screen",
            ),
            Node(
                package="teleop_fakes",
                executable="fake_arm_node",
                namespace=NAMESPACE,
                output="screen",
            ),
            ExecuteProcess(
                cmd=["ros2", "bag", "record", "-s", "mcap", "-o", bag, *topics],
                condition=IfCondition(LaunchConfiguration("record")),
                output="screen",
            ),
        ]
    )
