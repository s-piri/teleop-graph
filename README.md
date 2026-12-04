# teleop-graph

A ROS 2 Humble teleoperation graph for a robot arm (first target: the Nero).
A target stream from a teleoperator passes through a safety gate, which alone
publishes the command the follower arm receives. Logic lives in ROS-free Python
modules; the ROS nodes are thin wrappers around them.

The gate refuses motion that would take its command further than a per-joint
`max_lead` from the arm's measured position (in the arm config: 0.1 rad on the
Nero's arm joints, none on the gripper). Releasing the deadman or a stop
therefore leaves the arm at most `max_lead` to travel, even on an arm slower
than the gate's limits. Like the joint limits, the bound never moves the
command toward the measurement on its own, so a wrong or sagging measurement
cannot move the arm.

While the bound holds the command back, `gate/state` reports `catching up`
with `waiting for the arm: <joints>`: those joints are not keeping up with the
command. Check that the arm is enabled, and compare the arm's own speed
setting with the gate's `max_speed` and `max_accel`. If the arm is healthy,
the gate's limits outrun the bound: raise `max_accel` (the `max_lead` comment
in `nero.yaml` gives the speed the bound allows), not `max_lead`.

`following` means the command has reached the leader's target, not that the
arm is there; `feedback/joint_states` says where the arm is.

Packages: `teleop_contract` (topic names, arm configuration), `teleop_fakes`,
`teleop_gate`, `teleop_analysis`, `teleop_bringup`.

## Status

Simulation only. Nothing here connects to or moves a real arm.

## Running the tests

On Windows, with a virtual environment:

    python -m pip install -r requirements-dev.txt
    python -m pytest -q
    python -m ruff check .
    python -m ruff format --check .

Inside WSL (Ubuntu 22.04 with ROS 2 Humble, see `scripts/setup_wsl_humble.sh`):
`scripts/wsl_test.sh`.

## Operating the gate

The gate starts disarmed and sends nothing. Its services, in the arm's
namespace (`/nero/gate/arm` and so on), are all `std_srvs/srv/Trigger`:

- `gate/arm` arms it. If it refuses, the answer says why: no measurement yet,
  the newest one too old or rejected (and why), or a latched stop.
- `gate/disarm` disarms it; it sends nothing while disarmed.
- `gate/stop` latches a stop: the last command is held until the stop is
  cleared.
- `gate/clear` clears a latched stop, and only while disarmed.

Once armed, the gate follows only after it has seen the deadman released and
then pressed. `gate/state` (`diagnostic_msgs/DiagnosticArray`) carries the
state (disarmed, holding, catching up, following or stopped) and its reason,
and the gate node logs every change of either.

## Timing analysis

Record a simulated run (in WSL), arm the gate by hand, then stop it with Ctrl-C:

    ros2 launch teleop_bringup sim.launch.py record:=true script:='{"kind": "sine", "joint": 0, "amplitude": 0.15, "frequency_hz": 0.25, "press_at_s": 6.0}'
    ros2 service call /nero/gate/arm std_srvs/srv/Trigger

Call `gate/arm` before the script's `press_at_s` (6 s here). If it comes later,
the gate sees a deadman that was already held when it was armed and answers
`release the deadman first` for the rest of the run, which never releases it:
nothing is commanded, the bag holds no command, and the analysis stops with an
error naming `/nero/gate/joint_command`.

On Ctrl-C the launch prints "process has died, exit code -2" for each node.
That is normal.

Analyse the bag; this needs no ROS and writes `summary.json`, `periods.png` and
`tracking_<joint>.png`:

    python3 -m teleop_analysis bags/<name> --namespace /nero --out out/sim

A lag that cannot be measured is `null` in `summary.json`, with a note beside
it saying why. A motion that repeats within the search range of 1 s either
way (a sine faster than 0.5 Hz, say) also gets a note beside its lag giving
its period: lags that differ by a whole period cannot be told apart, and the
one nearest zero is reported.

The gate's limiter makes the command trail a moving target by about `v / (2a)`
seconds, where `v` is the target's speed and `a` the joint's `max_accel`: about
0.07 s in the example above at the starting limits. It shows up as
`target_to_command` in `summary.json` and is not ROS latency. It shrinks as
`max_accel` is raised; raise `max_accel` together with `max_speed`. The limiter
shapes speed and acceleration only; it is not a noise filter.

Bags and plots are git-ignored.
