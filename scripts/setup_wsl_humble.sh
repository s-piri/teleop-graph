#!/usr/bin/env bash
# Installs ROS 2 Humble on Ubuntu 22.04, following
# https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html
set -eo pipefail

if [ "$(lsb_release -rs)" != "22.04" ]; then
  echo "This script needs Ubuntu 22.04 (found $(lsb_release -rs)); Humble does not install elsewhere." >&2
  exit 1
fi

sudo apt-get update
sudo apt-get install -y software-properties-common curl
sudo add-apt-repository -y universe

ROS_APT_SOURCE_VERSION="$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F "tag_name" | awk -F\" '{print $4}')"
curl -fsSL -o /tmp/ros2-apt-source.deb \
  "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo "$VERSION_CODENAME")_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb

sudo apt-get update
sudo apt-get upgrade -y
sudo apt-get install -y \
  ros-humble-ros-base \
  ros-humble-rosbag2-storage-mcap \
  ros-humble-diagnostic-msgs \
  python3-colcon-common-extensions \
  python3-pytest \
  python3-numpy \
  python3-yaml \
  python3-matplotlib \
  python3-pip

pip install rosbags==0.11.11
# apt's pytest 6.2 is too old for pyproject.toml's consider_namespace_packages option.
python3 -m pip install 'pytest>=8.1'

echo "Done. Try: source /opt/ros/humble/setup.bash && ros2 pkg list"
