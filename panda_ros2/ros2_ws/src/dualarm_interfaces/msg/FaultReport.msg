std_msgs/Header header
uint8 KIND_GRASP_SLIP=1         # R1
uint8 KIND_ARM_FAILURE=2        # R2
uint8 KIND_PLACE_DEVIATION=3    # R3
uint8 KIND_SUPPORT_LOSS=4       # R4
uint8 KIND_HANDOVER_FAIL=5      # R5
uint8 KIND_PATH_BLOCKED=6       # R6
uint8 KIND_SPEED_DEGRADED=7     # R7
uint8 kind
bool persistent
string arm_id
string block_id
string slot_id
string active_node_id
string detail_json
