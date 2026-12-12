"""Pair free-space planner seeds with the corresponding frozen primitive trials."""
from __future__ import annotations
import hashlib
PARK_LABELS = ("post_place_park", "shared_ingress_idle_park",
               "idle_endpoint_park", "return_to_park")
SEED_BEARING = PARK_LABELS


def seed_bearing(primitive: str) -> bool:
    return primitive in SEED_BEARING or str(primitive).endswith("_free_join")


def baseline_seed_map(tasks) -> dict:
    """(symbolic_id, primitive, arm) -> baseline connect_free seed.

    In the frozen runner ``free()`` calls ``connect_free(seed=len(tasks)+721)``
    right before appending exactly one task, whose ``reference_order`` therefore
    equals the length used for the seed.  This makes the frozen seed for any
    retained primitive exactly ``reference_order + 721``.
    """
    rows = {}
    for task in tasks:
        meta = task.get("metadata") or {}
        primitive = meta.get("primitive")
        if not seed_bearing(primitive):
            continue
        key = (meta.get("symbolic_id"), primitive, task.get("arm"))
        rows.setdefault(key, []).append(int(task["reference_order"]) + 721)
    return rows


def paired_seed(seed_map: dict, action_id, primitive: str, arm: str):
    """Return (seed, matched, baseline_seed) with a deterministic fallback."""
    values = seed_map.get((action_id, primitive, arm))
    if values:
        return int(values[0]), True, int(values[0])
    digest = hashlib.sha256(
        f"m1|{action_id}|{primitive}|{arm}".encode("utf-8")).hexdigest()
    fallback = 721 + int(digest[:12], 16) % 1_000_000
    return fallback, False, None


def classify_free_plan(plan: dict, side: str, park_qs: dict) -> str:
    """Map a connect_free answer to direct / via_home / via_outboard / RRTConnect."""
    method = plan.get("method")
    if method == "direct":
        return "direct"
    if method == "via":
        path = plan.get("q_path") or []
        for q in path:
            for name, target in park_qs.items():
                if (len(q) == len(target)
                        and max(abs(a - b) for a, b in zip(q, target)) <= 1e-7):
                    return "via_home" if name == "home" else "via_outboard"
        return "via_home"
    return "RRTConnect"
