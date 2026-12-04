from setuptools import setup

package_name = "teleop_bringup"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/sim.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="teleop",
    maintainer_email="teleop@example.com",
    description="Launch files that wire the teleoperation graph.",
    license="Apache-2.0",
)
