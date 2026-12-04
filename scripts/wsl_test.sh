#!/usr/bin/env bash
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
bash "$REPO/scripts/wsl_build.sh"
source /opt/ros/humble/setup.bash
source "$HOME/teleop_ws/install/setup.bash"
# ROS's apt-installed pytest plugins (launch_testing, pytest_cov, ament_*) break or
# warn under the pip-installed pytest, and none of them is needed here.
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
cd "$REPO" && TELEOP_REQUIRE_ROS=1 python3 -m pytest -q
