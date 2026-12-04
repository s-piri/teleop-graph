# teleop-graph

A ROS 2 Humble teleoperation graph for a robot arm (first target: the Nero).
A target stream from a teleoperator passes through a safety gate, which alone
publishes the command the follower arm receives. Logic lives in ROS-free Python
modules; the ROS nodes are thin wrappers around them.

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

Inside WSL (Ubuntu 22.04 with ROS 2 Humble, see `scripts/setup_wsl_humble.sh`),
from Task 6 on: `scripts/wsl_test.sh`.

## Timing analysis

Record a simulated run (in WSL), arm the gate by hand, then stop it with Ctrl-C:

    ros2 launch teleop_bringup sim.launch.py record:=true       script:='{"kind": "sine", "joint": 0, "amplitude": 0.15, "frequency_hz": 0.25, "press_at_s": 6.0}'
    ros2 service call /nero/gate/arm std_srvs/srv/Trigger

Analyse the bag; this needs no ROS and writes `summary.json`, `periods.png` and
`tracking_<joint>.png`:

    python3 -m teleop_analysis bags/<name> --namespace /nero --out out/sim

Bags and plots are git-ignored.
