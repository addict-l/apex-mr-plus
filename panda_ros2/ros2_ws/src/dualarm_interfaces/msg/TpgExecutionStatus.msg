std_msgs/Header header
string plan_id
uint32 revision
string state                  # "IDLE" | "RUNNING" | "SAFE_STOPPING" | "PAUSED" | "SUCCEEDED" | "ABORTED"
string[] completed_nodes
string[] active_nodes
float64 progress_ratio
