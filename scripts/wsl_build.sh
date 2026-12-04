#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WS="$HOME/teleop_ws"
mkdir -p "$WS" && cd "$WS"
colcon build --base-paths "$REPO" --build-base "$WS/build" --install-base "$WS/install"
