"""Apply stock-layout transforms and verify the realized workcell layout."""
from __future__ import annotations
import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path
import numpy as np
import assembly_trace as frozen_runner
DECK = "Bridge_deck_12x4"
PIERS = (
    "Orange_01", "Orange_02", "Red_01", "Red_02",
    "Blue_01", "Blue_02", "Green_01", "Green_02",
)
PARTS = PIERS + (DECK,)


def _default(value):
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def read(path):
    with open(path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def json_sha256(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False, default=_default)
                          .encode("utf-8")).hexdigest()


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class Blocker(RuntimeError):
    def __init__(self, message, **detail):
        super().__init__(message)
        self.detail = detail


def actions_of(plan):
    return frozen_runner.parse_actions(plan)


def apply_layout(world, spec):
    """Overlay the frozen layout record on a freshly loaded BridgeWorld."""
    world.manifest["_p3_layout_id"] = spec["layout_id"]
    for name, row in spec["parts"].items():
        part = world.manifest["parts"][name]
        part["initial_bottom_m"] = [float(v) for v in row["initial_bottom_m"]]
        part["target_bottom_m"] = [float(v) for v in row["target_bottom_m"]]
        part["initial_mesh_pose"] = list(row["initial_mesh_pose"])
        part["target_mesh_pose"] = list(row["target_mesh_pose"])
    world.manifest["support_regions"] = deepcopy(spec["support_regions"])
    return world


def manifest_layout_sha(world):
    """Recompute the layout hash from the live world manifest (hard assertion)."""
    parts = {}
    for name in PARTS:
        row = world.manifest["parts"][name]
        parts[name] = {
            "initial_bottom_m": [round(float(v), 12) for v in row["initial_bottom_m"]],
            "target_bottom_m": [round(float(v), 12) for v in row["target_bottom_m"]],
        }
    supports = [{"slot": row["slot"], "part": row["part"],
                 "center_m": [round(float(v), 12) for v in row["center_m"]],
                 "bounds_xy_m": [[round(float(v), 12) for v in span]
                                 for span in row["bounds_xy_m"]]}
                for row in world.manifest["support_regions"]]
    return json_sha256({"layout_id": world.manifest.get("_p3_layout_id"), "parts": parts,
                        "support_regions": supports})


def apply_layout_and_initial(world, spec):
    """Overlay the layout, move the 9 bricks to stock, dump the initial state."""
    apply_layout(world, spec)
    initial = None
    for name, row in spec["parts"].items():
        world.set_bottom(name, np.asarray(row["initial_bottom_m"], dtype=float))
    state = world.state()
    result = world.apply_state(state)
    if isinstance(result, dict) and not result.get("ok", True):
        raise Blocker("layout initial state cannot be applied", layout=spec["layout_id"],
                      native=result)
    world._configure_query()
    return state
