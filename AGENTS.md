# Working in teleop-graph

A ROS 2 Humble teleoperation graph for a robot arm. All logic lives in ROS-free
Python modules; nodes are thin wrappers.

## Global constraints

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

## Reference code

`reference/master-slave/` is a verbatim copy of the lab's working, non-ROS Nero
teleop, kept to adapt from. Do not edit it. Colcon, ruff and pytest skip it. See
`docs/handover/2026-12-08-master-slave.md`.

## Verification

- `python -m pytest`
- `python -m ruff check .`
- `python -m ruff format --check .`
- Inside WSL: `scripts/wsl_test.sh` (builds, then runs every test including the ROS graph tests, none skipped).

## Deliberate decisions

**The limiter brakes along a discrete stopping curve and lands exactly on the goal — do not snap to the goal from further out.**
The plan's first algorithm jumped onto the goal whenever it was within one step,
which broke the acceleration limit and stepped backward when the target reversed.
The braking speed `-k + sqrt(k^2 + 2a|err|)` with `k = a*h/2` always leaves room to
stop; the landing snap fires only when moving toward the goal at no more than `a*h`.

**The limiter runs in fixed pieces of the nominal period and carries the time left over — do not step it by the raw tick length.**
The braking law assumes the next step is as long as this one. With raw tick lengths,
one long tick near the end of a move carried the command past its goal and back, so
uneven ticks bent the command. In fixed pieces they can only delay it.

**The lead bound refuses motion further than `max_lead` from the newest measurement and never pulls, and holding repeats the last command — do not clamp the command toward the measurement, and do not re-read the measurement while holding.**
A held command that a slow or stalled arm is still moving toward kept the arm moving
long after a release or a stop; refusing motion further than `max_lead` from the
measurement limits that to `max_lead`. Like the joint limits, the bound never moves the
command toward the measurement: a two-sided clamp let a wrong reading (0.0 on a joint at
0.8) or an arm settled further off than `max_lead` drive the arm with the leader still.
Re-seeding the hold from each new measurement would let gravity sag walk the arm
downward for the same reason. `waiting for the arm` is decided from the gate's state
(less speed allowed toward the bounded goal than toward the leader's) and stays at
least 0.5 s, so measurement noise cannot make it flicker. The gripper has no bound,
because a jaw stalled on an object is normal.

**The joint topics and the deadman use QoS depth 1 — do not add a queue.**
Only the newest target, deadman, measurement or command means anything. A queue
delivers old messages late, and the gate, which judges freshness by receipt, would
take them as fresh.

**The graph test spins every node on one single-threaded executor — do not switch it to a multi-threaded one.**
Humble's `MultiThreadedExecutor` never joins its thread pool, so a callback queued at
teardown can run after its node is destroyed. A single-threaded executor runs every
callback inside `spin_once`, so nothing is left running once its thread has stopped.

**`scripts/wsl_test.sh` sets `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` — keep it.**
ROS's apt-installed pytest plugins (`launch_testing`, `pytest_cov`, `ament_*`) break
or warn under the pip-installed pytest that `pyproject.toml` needs (8.1 or later),
and none of them is used here.

**Staleness is judged by receipt time on the gate's monotonic clock, never by message stamps.**
Stamps come from other nodes' clocks, which may be offset, step or belong to another
machine. Receipt time on `time.monotonic()` measures what the gate actually has in
hand. Stamps are for analysis only.
