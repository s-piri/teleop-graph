"""Topic and service names, relative to the per-arm namespace (for example ``/nero``)."""

TARGET_TOPIC = "teleop/joint_target"
DEADMAN_TOPIC = "teleop/deadman"
COMMAND_TOPIC = "gate/joint_command"
GATE_STATE_TOPIC = "gate/state"
MEASURED_TOPIC = "feedback/joint_states"

# The gate's std_srvs/Trigger services.
ARM_SERVICE = "gate/arm"
DISARM_SERVICE = "gate/disarm"
STOP_SERVICE = "gate/stop"
CLEAR_SERVICE = "gate/clear"
