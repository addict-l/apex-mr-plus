from glob import glob

from setuptools import setup


name = "dualarm_recovery_bringup"
setup(
    name=name, version="0.1.0", packages=[name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + name]),
        ("share/" + name, ["package.xml"]),
        ("share/" + name + "/launch", glob("launch/*.launch.py")),
        ("share/" + name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"], tests_require=["pytest"], zip_safe=False,
    maintainer="Panda SkillNet maintainers", maintainer_email="15070539830@163.com",
    description="Launch and integration tests for the Panda assembly workcell",
    license="LicenseRef-Undeclared",
    entry_points={"console_scripts": [
        "mock_scene_observer = dualarm_recovery_bringup.mock_scene_observer:main",
        "state_estimator_node = dualarm_recovery_bringup.state_estimator:main",
        "fault_monitor_node = dualarm_recovery_bringup.fault_monitor:main",
        "task_orchestrator_node = dualarm_recovery_bringup.orchestrator:main",
        "gripper_bridge_node = dualarm_recovery_bringup.gripper_bridge:main",
        "franka_feedback = dualarm_recovery_bringup.real_feedback:main",
        "generate_franka_deployment = dualarm_recovery_bringup.deployment:main",
        "panda_bag_audit = dualarm_recovery_bringup.bag_audit:main",
    ]},
)
