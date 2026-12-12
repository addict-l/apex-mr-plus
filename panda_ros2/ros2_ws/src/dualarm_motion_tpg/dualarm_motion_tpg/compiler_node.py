import json
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from dualarm_interfaces.msg import TpgGraph
from dualarm_interfaces.srv import CompileTpg
from .compiler import compile_tpg
from .context import CONTEXT_QOS, CONTEXT_TOPIC, graph_digest


class CompilerNode(Node):
    def __init__(self):
        super().__init__("tpg_compiler")
        self.context_pub = self.create_publisher(String, CONTEXT_TOPIC, CONTEXT_QOS)
        self.graph_pub = self.create_publisher(TpgGraph, "/tpg/compiled_graph", CONTEXT_QOS)
        self.fingers = {}
        self.create_subscription(JointState, "/joint_states", self.joints, qos_profile_sensor_data)
        self.create_service(CompileTpg, "/compile_tpg", self.compile)

    def joints(self, msg):
        positions = dict(zip(msg.name, msg.position))
        for side in ("left", "right"):
            finger = f"{side}_panda_finger_joint1"
            if finger in positions:
                self.fingers[side] = (time.monotonic(), positions[finger])

    def compile(self, request, response):
        try:
            metrics = {}
            now = time.monotonic()
            measured = {side: q for side, (stamp, q) in self.fingers.items() if now-stamp < 1.0}
            result = compile_tpg(request, metrics=metrics, measured_fingers=measured)
            if result.success:
                context = {
                    "sha256": graph_digest(result.graph),
                    "arm_mode": request.arm_mode,
                    "first_bringup": request.first_bringup,
                    "nodes": metrics["node_contexts"],
                    "parallel_nodes": metrics["parallel_nodes"],
                }
                if "relay_pose" in metrics:
                    context["relay_pose"] = metrics["relay_pose"]
                self.context_pub.publish(String(data=json.dumps(context, allow_nan=False)))
                self.graph_pub.publish(result.graph)
            return result
        except Exception as exc:
            self.get_logger().error(f"Compilation failed: {exc}")
            response.failure_reason = str(exc)
            return response


def main():
    rclpy.init()
    node = CompilerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
