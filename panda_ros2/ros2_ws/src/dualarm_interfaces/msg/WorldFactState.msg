std_msgs/Header header
string[] facts                # e.g. "at(b1, stock_1)", "held(A, b1)", "installed(b1, s1)", "free(B)"
ObjectPoseState[] objects
string[] dynamic_locations    # JSON or "dyn_k:x,y,z,yaw" entries for dropped/displaced blocks
bool structural_stable
