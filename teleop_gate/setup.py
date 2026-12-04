from setuptools import setup

package_name = "teleop_gate"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    entry_points={"console_scripts": ["gate_node = teleop_gate.node:main"]},
    maintainer="teleop",
    maintainer_email="teleop@example.com",
    description="Safety gate and joint limiter for the teleoperation graph.",
    license="Apache-2.0",
)
