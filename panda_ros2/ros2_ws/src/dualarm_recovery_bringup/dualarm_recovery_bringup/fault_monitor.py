"""Convert stamped workcell measurements into faults for the active TPG revision."""
from collections import deque
import json
import math

from diagnostic_msgs.msg import DiagnosticArray
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from dualarm_interfaces.msg import FaultReport, TpgExecutionStatus, WorldFactState
from dualarm_motion_tpg.context import CONTEXT_QOS, CONTEXT_TOPIC


R1, R2, R3, R4, R5, R6, R7 = range(1, 8)
MODE_NAMES = {0: "other", 1: "idle", 2: "move", 3: "guiding", 4: "reflex",
              5: "user_stopped", 6: "automatic_error_recovery"}
FAULT_QOS = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
EVENT_QOS = QoSProfile(depth=64, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def stamp_ns(stamp):
    return stamp.sec*10**9 + stamp.nanosec


def diagnostic_values(message):
    """Diagnostic KeyValues carry measurements, never preclassified fault IDs."""
    result = {}
    dimensions = {"O_F_ext_hat_K": 6, "tau_ext_hat_filtered": 7, "object_xyz_m": 3}
    scalars = {"speed_scaling", "grip_width_m", "support_load_n"}
    for status in message.status:
        for item in status.values:
            name, raw = item.key, item.value
            if name in dimensions:
                vector = json.loads(raw)
                if (not isinstance(vector, list) or len(vector) != dimensions[name]
                        or not all(type(x) in (float,int) and math.isfinite(x) for x in vector)):
                    raise ValueError("Invalid "+name)
                value = vector
            elif name in scalars:
                value = float(raw)
                if not math.isfinite(value) or value < 0 or (name == "speed_scaling" and value > 1):
                    raise ValueError("Invalid "+name)
            elif name in ("grasp_contact", "object_released"):
                if raw.lower() not in ("true","false"):
                    raise ValueError("Invalid "+name)
                value = raw.lower() == "true"
            elif name == "robot_mode":
                value = MODE_NAMES.get(int(raw)) if raw.isdigit() else raw.lower()
                if value not in MODE_NAMES.values():
                    raise ValueError("Invalid robot_mode")
            elif name == "object_id":
                value = raw
            else:
                continue
            if name in result:
                raise ValueError("Duplicate "+name)
            result[name] = value
    return result


def franka_values(message):
    # franka_ros2 Humble uses WrenchStamped and JointState; torques are in effort.
    wrench = message.o_f_ext_hat_k.wrench
    force, moment = wrench.force, wrench.torque
    values = {"robot_mode": MODE_NAMES[message.robot_mode],
              "O_F_ext_hat_K": [force.x,force.y,force.z,moment.x,moment.y,moment.z],
              "tau_ext_hat_filtered": list(message.tau_ext_hat_filtered.effort)}
    if (len(values["tau_ext_hat_filtered"]) != 7
            or not all(math.isfinite(v) for key in ("O_F_ext_hat_K","tau_ext_hat_filtered")
                       for v in values[key])):
        raise ValueError("Invalid franka_robot_state_broadcaster observation")
    return values


class Detector:
    def __init__(self, force_n=20., moment_nm=3., torque_nm=8., placement_m=.005,
                 grip_error_m=.002, support_n=.5):
        self.force, self.moment, self.torque = force_n, moment_nm, torque_nm
        self.placement, self.grip_error, self.support_threshold = placement_m, grip_error_m, support_n
        self.key = None
        self.active = {}
        self.frozen = set()
        self.status_ns = 0
        self.metadata = {}
        self.events = deque(maxlen=128)
        self.config = {}
        self.compiled = {}
        self.seen = {}
        self.conditions = {}
        self.bearing = {}
        self.samples = {}
        self.support_sites = {}

    def context(self, data):
        self.config = data
        self.metadata = {n["node_id"]:n for n in data.get("nodes",[])}

    def status(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        if stamp < self.status_ns:
            return
        key = (msg.plan_id,msg.revision)
        if key != self.key:
            self.seen.clear()
            self.frozen.clear()
            self.active.clear()
            self.bearing.clear()
            self.support_sites.clear()
        self.key, self.status_ns = key, stamp
        self.frozen.update(msg.completed_nodes)
        active = set(msg.active_nodes)-self.frozen if msg.state == "RUNNING" else set()
        self.active = {i:self.active.get(i,stamp) for i in active}

    def event(self, data):
        if data["event"] in ("start","done","finish"):
            self.events.append(data)
        if (data["plan_id"],data["revision"]) != self.key:
            return
        if data["event"] == "finish" and data["action_type"] == "support_on":
            self.support_sites[data["arm_id"]] = (data["block_id"],data["slot_id"])
        if data["event"] == "start" and data["action_type"] == "support_off":
            self.bearing.pop(data["arm_id"],None)
            self.support_sites.pop(data["arm_id"],None)

    def _nodes(self):
        if self.key is None:
            return []
        records = {r["node_id"]:r for r in self.events
                   if (r["plan_id"],r["revision"]) == self.key and r["event"] == "start"}
        config_matches = (self.config.get("plan_id"),self.config.get("revision")) == self.key
        return [records[i] | (self.metadata.get(i,{}) if config_matches else {})
                for i in self.active if i in records]

    def _compiled_node(self, node):
        if ((self.config.get("plan_id"),self.config.get("revision")) == self.key
                and self.config.get("graph_sha256") and self.config["graph_sha256"] == self.compiled.get("sha256")):
            return self.compiled["nodes"].get(node["node_id"], {})
        return {}

    def _slot_center(self, node, obj):
        relay = self.compiled.get("relay_pose",{})
        if (relay and self.config.get("graph_sha256") == self.compiled.get("sha256")
                and (relay["plan_id"],relay["revision"]) == self.key
                and relay["site"] == node.get("slot_id")):
            x,y,z = relay["world_xyz"]
            return [x,y,z+obj["size"][2]/2]
        task = self.config.get("task_data",{})
        for loc in task.get("location",[]) + task.get("slot",[]):
            if loc["id"] == node.get("slot_id"):
                x,y,z = loc["pos"]
                return [x,y,.4+z+obj["size"][2]/2]
        return None

    def _loads(self, values):
        loads = {}
        if "O_F_ext_hat_K" in values:
            w = values["O_F_ext_hat_K"]
            loads["O_F_ext_hat_K"] = max(math.hypot(*w[:3])/self.force, math.hypot(*w[3:])/self.moment)
        if "tau_ext_hat_filtered" in values:
            loads["tau_ext_hat_filtered"] = max(abs(x) for x in values["tau_ext_hat_filtered"])/self.torque
        return loads

    def observe(self, arm, ns, now, values, source="robot"):
        """Return fault reports and condition transitions for one measured sample."""
        if ns <= 0 or not 0 <= now-ns <= 1_000_000_000 or ns <= self.samples.get((arm,source),0):
            return [], []
        self.samples[arm,source] = ns
        faults, transitions = [], []
        mode = values.get("robot_mode")
        blocked_mode = mode in ("reflex","user_stopped","automatic_error_recovery")
        loads = self._loads(values)
        required = self.conditions.get((arm,R6),{}).get("loaded_channels",[])
        force_cleared = bool(required) and all(loads.get(ch,math.inf) < .5 for ch in required)
        # Observations clearing a stop must still be consumed while the action is paused.
        for kind, cleared in ((R2, mode in ("idle","move")),
                              (R6,force_cleared)):
            evidence = self.conditions.get((arm,kind))
            if evidence and cleared and ns > evidence["measured_stamp_ns"]:
                transitions.append(evidence | {"active":False,"measured_stamp_ns":ns,"evidence":values})
                del self.conditions[arm,kind]
        active = self._nodes()
        node = next((n for n in active if n["arm_id"] == arm), None)
        if node is None and arm in self.support_sites and "support_load_n" in values:
            # The supporting hand is held stationary while the other arm carries out insertion.
            node = next((n for n in active if n["arm_id"] != arm),None)
        if node is None or ns < self.active[node["node_id"]]:
            return faults, transitions
        action, block = node["action_type"],node.get("block_id","")
        scene = self._compiled_node(node)
        objects = scene.get("objects",[])
        carried = next((o for o in objects if o["attached_arm"] == arm),None)
        obj = next((o for o in objects if o["id"] == block),None)
        width = node.get("gripper_target_width",scene.get("gripper_target_width",-1.))
        grip_width = values.get("grip_width_m")
        lost_grip = (grip_width is not None and values.get("grasp_contact") is False)
        detects = []
        if blocked_mode:
            detects.append((R2,mode == "user_stopped",{}))
        high = [ch for ch,ratio in loads.items() if ratio >= 1.]
        if high:
            detects.append((R6,False,{"loaded_channels":high}))
        config_key = (self.config.get("plan_id"), self.config.get("revision"))
        current = self.config.get("speed_scales",{}).get(arm,1.) if config_key == self.key else 1.
        scale = values.get("speed_scaling")
        if scale is not None and scale < current:
            detects.append((R7,True,{"speed_scale":scale}))
        if (lost_grip and action in ("pick","handover") and 0 < width <= .08
                and (obj is None or width <= obj["size"][1]+self.grip_error)
                and grip_width < width-self.grip_error):
            detects.append((R5 if action=="handover" else R1,False,{}))
        elif (lost_grip and action in ("move","home") and carried is not None
                and grip_width < carried["size"][1] - self.grip_error):
            detects.append((R1,False,{"block_id":carried["id"]}))
        if (action == "place" and obj is not None and values.get("object_released") is True
                and values.get("object_id") == block and "object_xyz_m" in values):
            center = self._slot_center(node,obj)
            if center is not None:
                error = math.dist(center, values["object_xyz_m"])
                if error > self.placement:
                    detects.append((R3,False,{"expected_xyz_m":center,"position_error_m":error}))
        support = values.get("support_load_n")
        if support is not None:
            if support >= self.support_threshold and action == "support_on" and node["arm_id"] == arm:
                self.bearing[arm] = (block,node["slot_id"])
            elif support >= self.support_threshold and arm in self.support_sites:
                self.bearing[arm] = self.support_sites[arm]
            if (support < .2*self.support_threshold and arm in self.bearing and action != "support_off"):
                supported, site = self.bearing.pop(arm)
                detects.append((R4,False,{"block_id":supported,"slot_id":site}))
        for kind, persistent, extra in detects:
            key = (self.key,node["node_id"],arm,kind)
            if key in self.seen and not (kind == R7 and scale < self.seen[key]):
                continue
            previous = self.conditions.get((arm,kind))
            if previous and (previous["plan_id"],previous["revision"]) == self.key:
                continue
            self.seen[key] = scale if kind == R7 else ns
            event = {"plan_id":self.key[0],"revision":self.key[1],"active_node_id":node["node_id"],
                     "skill_step_id":node["skill_step_id"],"arm_id":arm,"block_id":block,
                     "slot_id":node.get("slot_id",""),"kind":kind,"persistent":persistent,
                     "measured_stamp_ns":ns,"evidence":values, **extra}
            faults.append(event)
            if kind in (R2,R6):
                self.conditions[arm,kind] = event
                transitions.append(event | {"active":True})
        return faults, transitions


class FaultMonitor(Node):
    def __init__(self):
        super().__init__("fault_monitor")
        mode = self.declare_parameter("arm_mode","dual").value
        hardware = self.declare_parameter("hardware_mode","mock").value
        if mode not in ("single","dual"):
            raise ValueError("Invalid arm_mode")
        params = [self.declare_parameter(name, value).value for name,value in (
            ("external_force_n",20.),("external_moment_nm",3.),("external_joint_torque_nm",8.),
            ("placement_error_m",.005),("grip_error_m",.002),("loaded_support_n",.5))]
        if not all(math.isfinite(v) and v > 0 for v in params):
            raise ValueError("Invalid detection threshold")
        self.detector = Detector(*params)
        self.tracked_owners = {}
        self.create_subscription(WorldFactState,"/scene/object_poses",self.scene,
                                 QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pub = self.create_publisher(FaultReport,"/fault_events",FAULT_QOS)
        self.condition = self.create_publisher(String,"/fault_monitor/condition",FAULT_QOS)
        self.create_subscription(TpgExecutionStatus,"/tpg/status",self.detector.status,
                                 QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        for topic, callback, qos in (
            ("/assembly/context", self.detector.context,CONTEXT_QOS),
            (CONTEXT_TOPIC, lambda data:setattr(self.detector,"compiled",data),CONTEXT_QOS),
            ("/tpg/events", self.detector.event,EVENT_QOS)):
            self.create_subscription(String,topic,lambda msg,fn=callback:self.json_message(msg,fn),qos)
        for arm in (("left",) if mode=="single" else ("left","right")):
            base = f"/{arm}_panda"
            robot_topic = base+"/franka_robot_state_broadcaster/robot_state"
            robot_type, reader = DiagnosticArray, diagnostic_values
            if hardware == "franka_real":
                try:
                    from franka_msgs.msg import FrankaRobotState
                    robot_type, reader = FrankaRobotState, franka_values
                except ImportError:
                    self.get_logger().info("Offline real-mode observation uses DiagnosticArray")
            self.create_subscription(robot_type,robot_topic,
                lambda msg,a=arm,fn=reader:self.sensor(msg,a,fn,"robot"),qos_profile_sensor_data)
            self.create_subscription(DiagnosticArray,base+"/workcell_observations",
                lambda msg,a=arm:self.sensor(msg,a,diagnostic_values,"workcell"),qos_profile_sensor_data)
            self.create_subscription(JointState,base+"/franka_gripper/joint_states",
                lambda msg,a=arm:self.sensor(msg,a,self.gripper_values,"gripper"),qos_profile_sensor_data)

    def json_message(self,msg,callback):
        try:
            callback(json.loads(msg.data))
        except (TypeError,ValueError,KeyError) as exc:
            self.get_logger().warning(f"Rejected invalid execution context: {exc}")

    @staticmethod
    def gripper_values(msg):
        # The vendor publishes width/2 twice and fills effort with constant zeros.
        if len(msg.name) != 2 or len(msg.position) != 2:
            return {}
        names = sorted(msg.name)
        first, second = msg.position
        if (not names[0].endswith("finger_joint1") or names[1] != names[0][:-1]+"2"
                or not all(0. <= q <= .04 for q in (first,second)) or abs(first-second) > 1.e-5):
            return {}
        return {"grip_width_m":first+second}

    def scene(self, msg):
        """A tracked object changing from held to free supplies a measured release position."""
        now = self.get_clock().now().nanoseconds
        for obj in msg.objects:
            ns = stamp_ns(obj.pose.header.stamp)
            if obj.pose.header.frame_id != "world" or not 0 <= now-ns <= 1_000_000_000:
                continue
            previous = self.tracked_owners.get(obj.object_id)
            if previous and ns <= previous[0]:
                continue
            if obj.attached and obj.attached_arm not in ("left","right"):
                continue
            self.tracked_owners[obj.object_id] = (ns, obj.attached_arm if obj.attached else "")
            if not obj.attached and previous and previous[1]:
                p = obj.pose.pose.position
                xyz = [p.x,p.y,p.z]
                if all(math.isfinite(v) for v in xyz):
                    self.process(obj.pose.header, previous[1], {"object_id":obj.object_id,
                                 "object_xyz_m":xyz,"object_released":True}, "scene/"+obj.object_id)

    def sensor(self,msg,arm,reader,source):
        try:
            values = reader(msg)
            self.process(msg.header,arm,values,source)
        except (ValueError,TypeError,KeyError) as exc:
            self.get_logger().warning(f"Rejected invalid {arm} observation: {exc}")
            return

    def process(self,header,arm,values,source):
        faults, conditions = self.detector.observe(arm, stamp_ns(header.stamp),
            self.get_clock().now().nanoseconds, values, source)
        for fault in faults:
            report = FaultReport(kind=fault["kind"], persistent=fault["persistent"],
                arm_id=arm,block_id=fault["block_id"],slot_id=fault["slot_id"],
                active_node_id=fault["active_node_id"],detail_json=json.dumps(fault,allow_nan=False))
            report.header = header
            self.pub.publish(report)
        for event in conditions:
            self.condition.publish(String(data=json.dumps(event,allow_nan=False)))


def main(args=None):
    rclpy.init(args=args)
    node = FaultMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
