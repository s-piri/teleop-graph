from setuptools import setup

package_name = "teleop_fakes"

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
    entry_points={
        "console_scripts": [
            "fake_arm_node = teleop_fakes.fake_arm_node:main",
            "fake_leader_node = teleop_fakes.fake_leader_node:main",
        ]
    },
    maintainer="teleop",
    maintainer_email="teleop@example.com",
    description="Fake arm and fake input sources for testing the teleoperation graph.",
    license="Apache-2.0",
)
