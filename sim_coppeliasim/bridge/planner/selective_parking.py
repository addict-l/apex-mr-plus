"""Check same-arm continuation, pending handovers and shared-space obligations before skipping a park."""
from __future__ import annotations
from assembly_trace import DECK, SIDES
PARKING_POLICY = "v3-selective-park-m1-same-arm"
M1_PREDICATE_REASONS = (
    "place", "empty_hand", "next_exists", "next_pick", "next_same_arm",
    "next_not_deck", "place_not_deck", "place_not_handover_feeder",
    "no_later_handover_dependency", "no_other_arm_symbolic_dependency",
    "no_corridor_veto",
)


def m1_skip_decision(actions, index, state, *, corridor_veto=False):
    """Decide whether the post-place outboard park may be skipped.

    Returns a dict with the boolean decision, the per-condition checks, the
    failing reasons, the symbolic id and the next action description.
    """
    action = actions[index]
    checks = {}
    notes = {}
    checks["place"] = action.get("kind") == "place"
    side = action.get("arm")
    parts = state.get("parts") or {}
    checks["empty_hand"] = (side in SIDES
                            and not any((row or {}).get("owner") == side
                                        for row in parts.values()))
    nxt = actions[index + 1] if index + 1 < len(actions) else None
    checks["next_exists"] = nxt is not None
    checks["next_pick"] = bool(nxt) and nxt.get("kind") == "pick"
    checks["next_same_arm"] = bool(nxt) and nxt.get("arm") == side
    checks["next_not_deck"] = bool(nxt) and nxt.get("part") != DECK
    checks["place_not_deck"] = action.get("part") != DECK
    prev = actions[index - 1] if index > 0 else None
    checks["place_not_handover_feeder"] = not (
        prev is not None and prev.get("kind") == "handover"
        and prev.get("part") == action.get("part"))
    dependents = [row for row in actions[index + 1:]
                  if action.get("id") in (row.get("dependencies") or [])]
    checks["no_later_handover_dependency"] = not any(
        row.get("kind") == "handover" for row in dependents)
    checks["no_other_arm_symbolic_dependency"] = not any(
        row.get("kind") != "handover" and row.get("arm") not in (None, side)
        for row in dependents)
    checks["no_corridor_veto"] = not corridor_veto
    reasons = [key for key in M1_PREDICATE_REASONS if not checks[key]]
    if nxt is not None:
        notes["next_action"] = {"id": nxt.get("id"), "kind": nxt.get("kind"),
                                "arm": nxt.get("arm"), "part": nxt.get("part")}
    notes["dependents"] = [row.get("id") for row in dependents]
    return {"skip": not reasons, "reasons": reasons, "checks": checks,
            "action_id": action.get("id"), "arm": side, "part": action.get("part"),
            "index": index, **notes}
