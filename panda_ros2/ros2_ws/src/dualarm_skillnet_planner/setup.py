from pathlib import Path
from os.path import relpath

from setuptools import find_packages, setup

name = "dualarm_skillnet_planner"
assets = Path(__file__).resolve().parents[3] / "assets"
workcell_tasks = sorted((assets / "panda_workcell").glob("*.toml"))
setup(
    name=name, version="0.1.0", packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + name]),
        ("share/" + name, ["package.xml"]),
        ("share/" + name + "/assets/skills", [relpath(assets / "skills/blocks_v1.toml")]),
        ("share/" + name + "/assets/panda_workcell", [relpath(path) for path in workcell_tasks]),
    ],
    install_requires=["setuptools"], tests_require=["pytest"], zip_safe=False,
    maintainer="Panda SkillNet maintainers", maintainer_email="15070539830@163.com",
    description="Symbolic planning and measured-state replanning services",
    license="LicenseRef-Undeclared",
    entry_points={"console_scripts": ["planner_node = dualarm_skillnet_planner.planner:main"]},
)
