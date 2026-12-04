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
