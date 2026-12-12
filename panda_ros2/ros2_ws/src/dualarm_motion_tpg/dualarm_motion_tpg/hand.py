"""Translate a verified Panda model-finger command to the original Hand API."""
import math


DRY_HAND_TOPIC = "/tpg/validated_gripper_dry_run"


def translate_hand(geometry, node, context, model_position, first_bringup, speed_scale):
    arm = node.arm_id
    width = node.gripper_target_width
    if arm not in ("left","right") or arm != context["arm"] or first_bringup is not True:
        raise ValueError("Expected an identified arm and first-bringup dry profile")
    if type(speed_scale) not in (int,float) or not 0 < speed_scale <= 1:
        raise ValueError("Invalid Hand speed scale")
    if not 0 <= width <= .08 or width != context["gripper_target_width"]:
        raise ValueError("Invalid Hand physical width")
    if model_position != geometry.finger_opening(width)/2 or model_position != context["end_finger_position"]:
        raise ValueError("Physical width disagrees with calibrated model position")
    # Move may also close the fingers to pregrasp or to set up an underside support.
    # A verified pinch in the node's postcondition distinguishes actual grasping.
    grip = (node.action_type in ("pick","handover") and
            f"grasp:{arm}:{node.block_id}" in context["after_gripper_rules"])
    force = node.gripper_force
    if not math.isfinite(force) or not 0 <= force <= 70.:
        raise ValueError("Hand force outside validated range")
    motion = "grasp" if grip else "move"
    # The vendor's full-opening speed is 0.10 m/s. Apply the 15% first-bringup profile.
    goal = {"width":width,"speed":.1*.15*speed_scale}
    if grip:
        if force < 30.:
            raise ValueError("Franka Hand continuous grasp requires 30–70 N")
        if context["finger_positions"][arm] < model_position:
            raise ValueError("A verified grasp cannot command opening")
        # Original Hand ROS driver defaults in franka_gripper_node.yaml.
        # Controller success cannot substitute for either physical finger contact.
        goal.update(force=force,epsilon={"inner":.005,"outer":.005})
    return {"mode":"offline_preview","physical_command_sent":False,"physical_feedback":False,
            "arm":arm,"node_id":node.node_id,"block_id":node.block_id,"action_type":node.action_type,
            "action_name":f"/{arm}_panda/franka_gripper/{motion}",
            "action_type_ros":"franka_msgs/action/"+motion.capitalize(),
            "goal":goal,"model_position_m":model_position,"max_effort_n":force,
            "speed_scale":float(speed_scale),"first_bringup":True}
