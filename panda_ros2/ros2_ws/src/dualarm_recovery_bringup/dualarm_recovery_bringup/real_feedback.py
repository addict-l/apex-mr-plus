"""Aggregate measured namespaced FER joint and gripper feedback for the workcell."""
from dataclasses import dataclass
import math
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import panda_geometry as pg
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState

from .deployment import arm_contract


@dataclass
class Sample:
    timestamp: int
    position: list
    velocity: list
    effort: list


class FeedbackFusion:
    def __init__(self, mode, *, max_age_s=.25, max_skew_s=.08):
        self.parts = {}
        self.names = {}
        self.samples = {}
        self.last_stamp = 0
        if mode not in ("single", "dual") or not (0 < max_skew_s <= max_age_s <= 1.):
            raise ValueError("Invalid workcell mode or feedback time limits")
        self.max_age = round(max_age_s*1e9)
        self.max_skew = round(max_skew_s*1e9)
        models = Path(get_package_share_directory("dualarm_geometry_cpp")) / "models"
        self.geometry = pg.Geometry(str(models/f"{mode}.urdf"), str(models/f"{mode}.srdf"))
        for side in ("left","right") if mode == "dual" else ("left",):
            contract = arm_contract(side,"")
            self.parts[side, "arm"] = contract["source_joint_names"]
            self.parts[side, "gripper"] = contract["source_finger_names"]
            self.names[side, "arm"] = contract["guard_joint_names"]
            self.names[side, "gripper"] = contract["guard_finger_names"]

    def ingest(self, key, msg, now):
        ns = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
        if ns <= 0 or not 0 <= now-ns <= self.max_age:
            raise ValueError("Stale or future feedback timestamp")
        previous = self.samples.get(key)
        if previous and ns <= previous.timestamp:
            return None
        index = {name:i for i,name in enumerate(msg.name)}
        names = self.parts[key]
        if (len(index) != len(msg.name) or not set(names) <= index.keys()
                or len(msg.position) != len(msg.name)):
            raise ValueError("Incomplete joint names or positions")

        def column(values):
            if not values:
                return []
            if len(values) != len(msg.name):
                raise ValueError("Incomplete joint measurement column")
            result = [values[index[name]] for name in names]
            if not all(map(math.isfinite,result)):
                raise ValueError("Non-finite joint measurement")
            return result

        q = column(msg.position)
        if key[1] == "gripper":
            if not all(0. <= v <= .04 for v in q) or abs(q[0]-q[1]) > 1.e-5:
                raise ValueError("Inconsistent FER gripper finger feedback")
            # The vendor reports physical half-width. Collision meshes model the
            # inner pads at a calibrated offset from the URDF prismatic joints.
            q = [self.geometry.finger_opening(2*v)/2 for v in q]
            # Vendor effort and velocity are placeholders. Only the width is sensed.
            # Preserve arm velocities once two fresh hand positions give a rate.
            velocity, effort = [], []
            if previous and ns-previous.timestamp <= self.max_age:
                dt = (ns-previous.timestamp)*1.e-9
                velocity = [(value-old)/dt for value,old in zip(q,previous.position)]
        else:
            velocity, effort = column(msg.velocity), column(msg.effort)
        self.samples[key] = Sample(ns,q,velocity,effort)
        if self.samples.keys() != self.parts.keys():
            return None
        times = [item.timestamp for item in self.samples.values()]
        oldest = min(times)
        if oldest <= self.last_stamp or now-oldest > self.max_age or max(times)-oldest > self.max_skew:
            return None
        self.last_stamp = oldest
        result = JointState()
        result.header.stamp.sec,result.header.stamp.nanosec = divmod(oldest,10**9)
        result.name = [name for k in self.parts for name in self.names[k]]
        for field in ("position","velocity","effort"):
            columns = [getattr(self.samples[k],field) for k in self.parts]
            if all(columns):
                setattr(result,field,[v for col in columns for v in col])
        return result


class FrankaFeedback(Node):
    def __init__(self):
        super().__init__("franka_feedback")
        mode = self.declare_parameter("arm_mode","dual").value
        self.fusion = FeedbackFusion(mode)
        qos = QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        self.pub = self.create_publisher(JointState,"/joint_states",qos)
        arm_topic = self.declare_parameter("arm_state_topic","franka/joint_states").value
        if arm_topic not in ("franka/joint_states","joint_states"):
            raise ValueError("Invalid namespaced arm state source")
        for key in self.fusion.parts:
            side,kind = key
            parameter = f"{side}_{kind}_joint_names"
            names = list(self.declare_parameter(parameter,self.fusion.parts[key]).value)
            if (len(names) != len(self.fusion.parts[key]) or len(set(names)) != len(names)
                    or not all(isinstance(name,str) and name for name in names)):
                raise ValueError(f"Invalid {parameter}")
            self.fusion.parts[key] = names
            suffix = arm_topic if kind=="arm" else "franka_gripper/joint_states"
            self.create_subscription(JointState,f"/{side}_panda/{suffix}",
                                     lambda msg,k=key:self.receive(k,msg),qos)

    def receive(self, key, msg):
        try:
            merged = self.fusion.ingest(key,msg,self.get_clock().now().nanoseconds)
        except ValueError as error:
            self.fusion.samples.pop(key,None)
            self.get_logger().warning(f"Rejected {key} feedback: {error}",throttle_duration_sec=1.)
            return
        if merged is not None:
            self.pub.publish(merged)


def main():
    rclpy.init()
    node = FrankaFeedback()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt,ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
