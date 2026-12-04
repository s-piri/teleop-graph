from setuptools import setup

package_name = "teleop_contract"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    package_data={package_name: ["config/*.yaml"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="teleop",
    maintainer_email="teleop@example.com",
    description="Topic names and arm configuration shared by the teleoperation graph.",
    license="Apache-2.0",
)
