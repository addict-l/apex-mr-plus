"""Validate the installed Panda kinematics, geometry, and mock hardware description."""

from pathlib import Path
from xml.etree import ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import pytest
import xacro


@pytest.fixture(params=["single", "dual"])
def model(request):
    share = Path(get_package_share_directory("dualarm_description"))
    mappings = {"arm_mode": request.param, "hardware_mode": "mock"}

    def load(relative):
        return ET.fromstring(xacro.process_file(str(share / relative), mappings=mappings).toxml())

    arms = ("left", "right") if request.param == "dual" else ("left",)
    return load("urdf/panda.urdf.xacro"), load("srdf/panda.srdf.xacro"), arms


def test_panda_kinematics_and_geometry(model):
    robot, _, arms = model
    reference_share = Path(get_package_share_directory("moveit_resources_panda_description"))
    reference = ET.parse(reference_share / "urdf" / "panda.urdf")
    links = {link.attrib["name"]: link for link in robot.findall("link")}
    assert links["worktable"].find("collision/geometry/box") is not None
    assert "assembly_slot" in links
    assert len(robot.findall("joint[@type='revolute']")) == 7 * len(arms)
    assert len(robot.findall("joint[@type='prismatic']")) == 2 * len(arms)
    for side in arms:
        prefix = f"{side}_panda_"
        for n in range(1, 8):
            joint = robot.find(f"joint[@name='{prefix}joint{n}']")
            source = reference.find(f"joint[@name='panda_joint{n}']")
            assert joint.get("type") == "revolute"
            assert joint.find("parent").get("link") == f"{prefix}link{n-1}"
            assert joint.find("child").get("link") == f"{prefix}link{n}"
            for tag, field in (("axis", "xyz"), ("origin", "xyz"), ("origin", "rpy")):
                actual = [float(x) for x in joint.find(tag).attrib[field].split()]
                expected = [float(x) for x in source.find(tag).attrib[field].split()]
                assert actual == pytest.approx(expected, abs=1e-8)
        for name in ["hand", "leftfinger", "rightfinger", *(f"link{i}" for i in range(8))]:
            link = links[prefix + name]
            for geometry_type in ("visual", "collision"):
                mesh = link.find(f"{geometry_type}/geometry/mesh").attrib["filename"]
                assert mesh.startswith("package://")
                package, path = mesh.removeprefix("package://").split("/", 1)
                assert (Path(get_package_share_directory(package)) / path).is_file(), mesh


def test_mock_hardware_and_finger_mimic(model):
    robot, _, arms = model
    systems = robot.findall("ros2_control")
    assert len(systems) == len(arms)
    for system in systems:
        assert system.get("type") == "system"
        assert system.findtext("hardware/plugin") == "mock_components/GenericSystem"
    registered = [j.get("name") for system in systems for j in system.findall("joint")]
    actuated = [j.get("name") for j in robot.findall("joint") if j.get("type") != "fixed"]
    assert sorted(registered) == sorted(actuated)
    for name in actuated:
        control_joint = robot.find(f"ros2_control/joint[@name='{name}']")
        assert control_joint.find("state_interface[@name='position']") is not None
        if robot.find(f"joint[@name='{name}']/mimic") is None:
            assert control_joint.find("command_interface[@name='position']") is not None
        else:
            driver = name.replace("finger_joint2", "finger_joint1")
            assert robot.find(f"joint[@name='{name}']/mimic").get("joint") == driver
            assert control_joint.findtext("param[@name='mimic']") == driver


def test_srdf_groups_and_permitted_contact_pairs(model):
    robot, semantic, arms = model
    assert semantic.get("name") == robot.get("name")
    links = {node.get("name") for node in robot.findall("link")}
    pairs = set()
    for entry in semantic.findall("disable_collisions"):
        a, b = entry.attrib["link1"], entry.attrib["link2"]
        assert a in links and b in links and a != b
        assert not ({a.split("_")[0], b.split("_")[0]} == {"left", "right"})
        pairs.add(frozenset((a, b)))
    for side in arms:
        prefix = f"{side}_panda_"
        chain = semantic.find(f"group[@name='{side}_arm']/chain")
        assert chain.get("base_link") == prefix + "link0"
        assert chain.get("tip_link") == prefix + "hand_tcp"
        assert frozenset(("worktable", prefix + "link0")) in pairs
        assert frozenset(("worktable", prefix + "hand")) not in pairs
        for n in range(7):
            assert frozenset((prefix + f"link{n}", prefix + f"link{n+1}")) in pairs
