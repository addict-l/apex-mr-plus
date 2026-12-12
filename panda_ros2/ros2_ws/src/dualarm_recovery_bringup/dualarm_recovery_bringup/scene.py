"""Panda workcell frames and measured, timestamped assembly observations."""
from collections import deque
import json
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from dualarm_interfaces.msg import ObjectPoseState, WorldFactState
from dualarm_motion_tpg.context import CONTEXT_QOS, CONTEXT_TOPIC
from dualarm_motion_tpg.compiler import TABLE_Z, measured_pose, translation
from dualarm_motion_tpg.executor import JointFeedback
import numpy as np
import panda_geometry as pg
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import String
import tomli


SNAPSHOT_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
EVENT_QOS = QoSProfile(depth=64, durability=DurabilityPolicy.TRANSIENT_LOCAL)
ARM_NAMES = {"left": "A", "right": "B"}
EPS = 1024 * np.finfo(float).eps


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1.e-9


def scene_object(name, size, pose, arm=""):
    obj = pg.SceneObject()
    obj.id, obj.size, obj.pose, obj.attached_arm = name, np.asarray(size), pose, arm
    return obj


def observed_object(msg):
    size = np.asarray(msg.size_xyz)
    if (not msg.object_id or not np.isfinite(size).all() or min(size) <= 0
            or msg.pose.header.frame_id != "world"
            or (msg.attached and msg.attached_arm not in ARM_NAMES) or (not msg.attached and msg.attached_arm)):
        raise ValueError("Invalid world-frame observation")
    pose = measured_pose(msg.pose)
    if not np.isfinite(pose).all():
        raise ValueError("Non-finite object pose")
    return scene_object(msg.object_id, size, pose)


def pose_message(obj, world, stamp):
    msg = ObjectPoseState(object_id=obj.id, size_xyz=obj.size.tolist(),
                          attached=bool(obj.attached_arm), attached_arm=obj.attached_arm)
    msg.pose.header.frame_id, msg.pose.header.stamp = "world", stamp
    p = msg.pose.pose
    p.position.x,p.position.y,p.position.z = world[:3,3].tolist()
    q = Rotation.from_matrix(world[:3,:3]).as_quat().tolist()
    p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w = q
    return msg


class Workcell:
    def __init__(self, context):
        self.plan = context["plan_id"]
        mode = context["arm_mode"]
        self.arms = list(ARM_NAMES) if mode == "dual" else ["left"]
        self.task = context["task_data"]
        models = Path(get_package_share_directory("dualarm_geometry_cpp"))/"models"
        self.geo = pg.Geometry(str(models/f"{mode}.urdf"),str(models/f"{mode}.srdf"))
        catalog_path = Path(context["task_toml_path"]).parent/self.task["blocks_catalog"]
        with catalog_path.open("rb") as stream:
            self.types = tomli.load(stream)["type"]
        self.blocks = {b["id"]: b for b in self.task["block"]}
        self.slots = {s["id"]: s for s in self.task.get("slot", [])}
        self.locations = {p["id"]: p for p in self.task["location"]}
        self.sites = {p["id"]:np.asarray(p["pos"])+[0.,0.,TABLE_Z]
                      for p in [*self.locations.values(),*self.slots.values()]}
        self.events = {}
        self.last_site = {}
        self.support = {}
        self.revise(context)

    def revise(self, context):
        self.revision = context["revision"]
        self.steps = {step["step_id"]:step for step in context["schedule"]}
        self.events.clear()

    def world(self, obj, state):
        return self.geo.fk(obj.attached_arm, state) @ obj.pose if obj.attached_arm else obj.pose

    def event(self, row):
        if row.get("plan_id") != self.plan or row.get("revision") != self.revision:
            return
        arm,kind,edge = row["arm_id"], row["action_type"], row["event"]
        if arm not in self.arms:
            return
        if edge == "start":
            self.events[arm] = row
        elif edge == "finish" and self.events.get(arm, {}).get("node_id") == row["node_id"]:
            if kind == "support_on":
                self.support[arm] = row["slot_id"]
            elif kind == "support_off":
                self.support.pop(arm,None)
            if row["slot_id"]:
                self.last_site[arm] = row["slot_id"]
            self.events.pop(arm, None)

    def bilateral(self, arm, obj, state):
        rules = [f"grasp:{arm}:{obj.id}", f"support:worktable:{obj.id}"]
        if obj.attached_arm and obj.attached_arm != arm:
            rules.append(f"handover:{obj.attached_arm}:{arm}:{obj.id}")
        elif obj.attached_arm:
            for event in self.events.values():
                if event["action_type"]=="handover" and event["block_id"]==obj.id:
                    other = "left" if arm=="right" else "right"
                    rules.append(f"handover:{arm}:{other}:{obj.id}")
                    break
        return self.geo.inspect(state, [obj], rules).collision_free


class SceneNode(Node):
    """Bind observations and joint feedback to the active task revision."""
    def __init__(self, name):
        super().__init__(name)
        self.workcell = None
        self.joints = JointFeedback()
        self.samples = deque(maxlen=128)
        self.relay_graph = None
        self.relay_poses = {}
        self.create_subscription(String,CONTEXT_TOPIC,self.receive_compiled_relay,CONTEXT_QOS)
        self.create_subscription(String,"/assembly/context",self.receive_context,SNAPSHOT_QOS)
        self.create_subscription(String,"/tpg/events",self.event,EVENT_QOS)
        self.create_subscription(JointState,"/joint_states",self.feedback,qos_profile_sensor_data)

    def receive_compiled_relay(self, msg):
        try:
            data = json.loads(msg.data)
            relay = data.get("relay_pose")
            if relay:
                self.relay_poses[data["sha256"]] = relay
                if len(self.relay_poses) > 8:
                    self.relay_poses.pop(next(iter(self.relay_poses)))
                self.apply_relay()
        except (ValueError, TypeError, KeyError) as exc:
            self.get_logger().error(f"Invalid compiled relay context: {exc}")

    def apply_relay(self):
        relay = self.relay_poses.get(self.relay_graph)
        cell = self.workcell
        if (cell and relay and relay["plan_id"] == cell.plan and relay["revision"] == cell.revision
                and relay["site"] == cell.task.get("relay_zone",{}).get("site")):
            cell.sites[relay["site"]] = np.asarray(relay["world_xyz"],dtype=float)

    def receive_context(self, msg):
        try:
            data = json.loads(msg.data)
            if self.workcell is None or self.workcell.plan != data["plan_id"]:
                self.workcell = Workcell(data)
                self.samples.clear()
                self.reset()
            elif data["revision"] > self.workcell.revision:
                self.workcell.revise(data)
            if data["revision"] == self.workcell.revision:
                self.relay_graph = data.get("graph_sha256")
                self.apply_relay()
        except (TypeError,ValueError,KeyError,OSError) as exc:
            self.get_logger().error(f"Invalid assembly context: {exc}")

    def feedback(self, msg):
        self.joints.update(msg)
        if self.workcell:
            try:
                state,stamp,_,_ = self.joints.read(self.workcell.arms,self.now(),.5)
            except ValueError:
                return
            if not self.samples or stamp > self.samples[-1][0]:
                self.samples.append((stamp,msg.header.stamp,state))
                self.on_sample(state)

    def event(self, msg):
        if self.workcell is None:
            return
        try:
            row=json.loads(msg.data)
            # A finish arrives after the executor has confirmed the real endpoint.
            if self.samples and row["event"]=="finish":
                self.on_sample(self.samples[-1][2])
            self.workcell.event(row)
        except (TypeError,ValueError,KeyError) as exc:
            self.get_logger().error(f"Invalid executor event: {exc}")

    def on_sample(self, state):
        pass

    def now(self):
        return self.get_clock().now().nanoseconds*1.e-9

    def snapshot(self, objects, stamp):
        msg=WorldFactState(objects=objects)
        msg.header.frame_id,msg.header.stamp="world",stamp
        return msg


def spin(factory):
    rclpy.init()
    node=factory()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt,ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
