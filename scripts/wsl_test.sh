#!/usr/bin/env bash
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
bash "$REPO/scripts/wsl_build.sh"
source /opt/ros/humble/setup.bash
source "$HOME/teleop_ws/install/setup.bash"
cd "$REPO" && TELEOP_REQUIRE_ROS=1 python3 -m pytest -q
