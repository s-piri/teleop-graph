# Working in teleop-graph

A ROS 2 Humble teleoperation graph for a robot arm. All logic lives in ROS-free
Python modules; nodes are thin wrappers.

## Global constraints

- New repository at `C:\development\teleop-graph`, branch `main`. Nothing is added to `quest-lerobot`.
- ROS 2 Humble. Code uses Python 3.10 syntax only (Humble's interpreter); pure tests also pass on Windows Python 3.12.
- The three joint topics are `sensor_msgs/JointState`, relative names inside a per-arm namespace (`/nero`): `teleop/joint_target`, `gate/joint_command`, `feedback/joint_states`.
- Arm joints are in radians. The gripper is one extra entry, jaw opening in metres. Joint names are the follower URDF's.
- Target, command and measurement are never merged or substituted for each other.
- Only the gate publishes `gate/joint_command`.
- The gate ticks at 200 Hz. Target, deadman and feedback staleness limit: 200 ms, judged by the gate's own monotonic receipt time, never by message stamps.
- Every published joint message carries a header stamp from the node that produced it.
- No automated test connects to or moves a real arm. Nothing in the code calls an SDK or vendor "disable"; faults hold position.
- Logic lives in modules that import no `rclpy`; nodes wrap them.
- Bags, plots and datasets are never committed. Shell scripts are LF line endings.
- Verification for every task: `python -m pytest` and `python -m ruff check .` and `python -m ruff format --check .` on Windows; from Task 6 on, also `scripts/wsl_test.sh` inside WSL.

## Verification

- `python -m pytest`
- `python -m ruff check .`
- `python -m ruff format --check .`
