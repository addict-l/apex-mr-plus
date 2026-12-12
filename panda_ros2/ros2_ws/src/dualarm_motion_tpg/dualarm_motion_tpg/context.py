"""Bind a compiler's scene snapshot to the exact graph sent for execution."""
import hashlib
import json

from rclpy.qos import DurabilityPolicy, QoSProfile
from rosidl_runtime_py.convert import message_to_ordereddict


CONTEXT_TOPIC = "/tpg/compiled_context"
CONTEXT_QOS = QoSProfile(depth=8, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def graph_digest(graph):
    # A canonical representation avoids middleware-specific CDR padding bytes.
    encoded = json.dumps(message_to_ordereddict(graph), allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
