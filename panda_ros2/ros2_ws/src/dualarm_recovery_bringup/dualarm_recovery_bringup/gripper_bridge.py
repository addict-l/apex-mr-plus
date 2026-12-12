"""Original Hand action adapter for offline, manually activated deployment rehearsal."""
from collections import OrderedDict
import json
from pathlib import Path
import re
import threading
from types import SimpleNamespace

from ament_index_python.packages import get_package_share_directory
from control_msgs.action import GripperCommand
from dualarm_interfaces.msg import TpgExecutionStatus
import panda_geometry as pg
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.lifecycle import LifecycleNode, TransitionCallbackReturn
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

from dualarm_motion_tpg.context import CONTEXT_QOS, CONTEXT_TOPIC
from dualarm_motion_tpg.hand import DRY_HAND_TOPIC, translate_hand


def vendor_goal(preview):
    """Materialize the generated vendor Goal when the optional IDL is installed."""
    try:
        from franka_msgs.action import Move, Grasp
    except ImportError:
        return None
    kind = preview["action_type_ros"]
    goal_class = {"franka_msgs/action/Move":Move,"franka_msgs/action/Grasp":Grasp}[kind].Goal
    goal = goal_class()
    fields = preview["goal"]
    goal.width, goal.speed = fields["width"], fields["speed"]
    if kind.endswith("/Grasp"):
        goal.force = fields["force"]
        goal.epsilon.inner,goal.epsilon.outer = fields["epsilon"]["inner"],fields["epsilon"]["outer"]
    return goal


class OfflineHand:
    """A ROS GripperCommand can claim one recent, independently checked dry command."""
    def __init__(self, arm):
        self.arm = arm
        self.permits = OrderedDict()
        self.consumed = {}
        self.blocked = OrderedDict()

    def revoke(self, plan, revision):
        key = (plan,revision)
        self.blocked[key] = True
        if len(self.blocked) > 64:
            self.blocked.popitem(last=False)
        self.permits = OrderedDict((k,p) for k,p in self.permits.items()
                                   if (p["plan_id"],p["revision"]) != key)

    def register(self, preview, compiled, geometry, now):
        if (preview["arm"] != self.arm or preview["mode"] != "offline_preview"
                or preview["physical_command_sent"] is not False or preview["physical_feedback"] is not False
                or type(preview["stamp_ns"]) is not int or not 0 <= now-preview["stamp_ns"] <= 2_000_000_000
                or (preview["plan_id"],preview["revision"]) in self.blocked
                or not re.fullmatch("[0-9a-f]{32}",preview["goal_id"])
                or not re.fullmatch("[0-9a-f]{64}",preview["graph_sha256"])
                or compiled["sha256"] != preview["graph_sha256"]
                or compiled["first_bringup"] is not True):
            raise ValueError("Unbound or stale Hand preview")
        node_id = preview["node_id"]
        ctx = compiled["nodes"][node_id]
        node = SimpleNamespace(node_id=node_id, arm_id=self.arm, action_type=ctx["action_type"],
                               block_id=ctx["block_id"], gripper_force=ctx["gripper_force"],
                               gripper_target_width=ctx["gripper_target_width"])
        trusted = translate_hand(geometry,node,ctx,preview["model_position_m"],
                                 preview["first_bringup"],preview["speed_scale"])
        if any(trusted[k] != preview[k] for k in trusted):
            raise ValueError("Hand payload differs from the verified compiler context")
        key = (preview["goal_id"],node_id)
        self.consumed = {k:stamp for k,stamp in self.consumed.items() if now-stamp <= 2_000_000_000}
        if key in self.consumed or key in self.permits:
            raise ValueError("Duplicate Hand preview")
        self.permits[key] = preview
        while len(self.permits) > 64:
            self.permits.popitem(last=False)
        return preview

    def claim(self, command, now):
        for key,preview in list(self.permits.items()):
            if not 0 <= now-preview["stamp_ns"] <= 2_000_000_000:
                del self.permits[key]
            elif command.position == preview["model_position_m"] and command.max_effort == preview["max_effort_n"]:
                del self.permits[key]
                self.consumed[key] = preview["stamp_ns"]
                return preview
        return None


class GripperBridge(LifecycleNode):
    def __init__(self):
        super().__init__("gripper_bridge")
        self.arm = self.declare_parameter("arm_id","left",ParameterDescriptor(read_only=True)).value
        if self.arm not in ("left","right"):
            raise ValueError("Expected left or right arm_id")
        self.offline = OfflineHand(self.arm)
        self.active = False
        self.pending = None
        self.geometry = None
        self.contexts = OrderedDict()
        self.lock = threading.RLock()
        self.group = ReentrantCallbackGroup()
        self.preview_pub = self.create_publisher(String,"~/preview",CONTEXT_QOS)
        self.create_subscription(String,CONTEXT_TOPIC,self.compiled_context,CONTEXT_QOS)
        self.create_subscription(String,DRY_HAND_TOPIC,self.approve,64)
        self.create_subscription(TpgExecutionStatus,"/tpg/status",self.status,
                                 QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.server = ActionServer(self,GripperCommand,f"/{self.arm}_gripper/gripper_cmd",
            goal_callback=self.accept,cancel_callback=self.cancel,execute_callback=self.execute,
            callback_group=self.group)

    def on_configure(self,state):
        models = Path(get_package_share_directory("dualarm_geometry_cpp"))/"models"
        self.geometry = pg.Geometry(str(models/"single.urdf"),str(models/"single.srdf"))
        return super().on_configure(state)

    def on_activate(self,state):
        result = super().on_activate(state)
        with self.lock:
            self.active = result == TransitionCallbackReturn.SUCCESS
        return result

    def disable(self):
        with self.lock:
            self.active = False
            self.offline.permits.clear()

    def on_deactivate(self,state):
        self.disable()
        return super().on_deactivate(state)

    def on_cleanup(self,state):
        self.disable()
        self.geometry = None
        return super().on_cleanup(state)

    def on_shutdown(self,state):
        self.disable()
        return super().on_shutdown(state)

    def compiled_context(self,msg):
        try:
            ctx = json.loads(msg.data)
            with self.lock:
                self.contexts[ctx["sha256"]] = ctx
                if len(self.contexts)>8:
                    self.contexts.popitem(last=False)
        except (KeyError,ValueError,TypeError) as exc:
            self.get_logger().warning(str(exc))

    def status(self,msg):
        if msg.state in ("ABORTED","SAFE_STOPPING","PAUSED"):
            with self.lock:
                self.offline.revoke(msg.plan_id,msg.revision)

    def approve(self,msg):
        try:
            data = json.loads(msg.data)
            if data["arm"] != self.arm:
                return
            with self.lock:
                if not self.active:
                    return
                preview = self.offline.register(data,self.contexts[data["graph_sha256"]],self.geometry,
                                                self.get_clock().now().nanoseconds)
                self.publish(preview,"verified_dry_run")
        except (KeyError,ValueError,TypeError,OverflowError) as exc:
            self.get_logger().warning(f"Rejected Hand preview: {exc}")

    def publish(self,preview,source):
        # A site adapter can consume this schema as an offline deployment artifact.
        # No vendor ActionClient is created, even when franka_msgs is installed.
        message = preview | {"source":source,"native_goal_constructed":vendor_goal(preview) is not None}
        self.preview_pub.publish(String(data=json.dumps(message,allow_nan=False)))

    def accept(self,request):
        with self.lock:
            if self.active and self.pending is None:
                self.pending = self.offline.claim(request.command,self.get_clock().now().nanoseconds)
                if self.pending is not None:
                    return GoalResponse.ACCEPT
        return GoalResponse.REJECT

    def cancel(self,_goal):
        with self.lock:
            return CancelResponse.ACCEPT if self.pending is not None else CancelResponse.REJECT

    def execute(self,goal):
        with self.lock:
            preview = self.pending
            try:
                if goal.is_cancel_requested:
                    goal.canceled()
                else:
                    if (self.active and preview and
                            (preview["plan_id"],preview["revision"]) not in self.offline.blocked):
                        self.publish(preview,"gripper_command_preview")
                    # GripperCommand has no dry-run result. Never claim physical completion.
                    goal.abort()
            finally:
                self.pending = None
        return GripperCommand.Result(position=float("nan"),effort=float("nan"),
                                     stalled=False,reached_goal=False)


def main(args=None):
    rclpy.init(args=args)
    node = GripperBridge()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt,ExternalShutdownException):
        pass
    finally:
        node.disable()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
