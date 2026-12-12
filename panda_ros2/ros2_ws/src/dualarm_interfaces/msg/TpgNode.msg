string node_id
string arm_id                 # "left" or "right"
string action_type            # "move" | "pick" | "place" | "handover" | "support_on" | "support_off" | "home"
string skill_step_id
string block_id
string slot_id
trajectory_msgs/JointTrajectory trajectory
float64 gripper_target_width  # meters, <0 if unchanged
float64 gripper_force         # Newtons
bool is_critical_contact
