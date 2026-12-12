"""Decide when final parking motion is redundant after a completed placement."""
from __future__ import annotations
SIDES = ("A", "B")
M4_REASONS = (
    "last_symbolic_action",
    "action_is_place",
    "part_released",
    "retreat_open_completed",
    "both_arms_empty",
    "no_pending_obligation",
    "no_pending_handover",
    "no_support_obligation",
)


def _owners(state):
    parts = (state or {}).get("parts") or {}
    return {name: (row or {}).get("owner") for name, row in parts.items()}


def m4_skip_decision(actions, index, state, *, released, retreat_open_completed,
                     pending_handover=False, support_obligations=0,
                     part_seated=True):
    """Decide whether the single final ``post_place_park`` may be skipped.

    ``actions`` is the frozen symbolic plan; ``index`` is the position of the
    just-completed action.  Returns a fully auditable decision dict.
    """
    action = actions[index] if 0 <= index < len(actions) else {}
    owners = _owners(state)
    held = sorted(name for name, owner in owners.items() if owner in SIDES)
    checks = {
        "last_symbolic_action": index == len(actions) - 1,
        "action_is_place": action.get("kind") == "place",
        "part_released": bool(released) and owners.get(action.get("part")) is None,
        "retreat_open_completed": bool(retreat_open_completed),
        "both_arms_empty": not held,
        "no_pending_obligation": index == len(actions) - 1,
        "no_pending_handover": not pending_handover and not held,
        "no_support_obligation": int(support_obligations or 0) == 0,
    }
    # A seated final part is required by the frozen place() seating demand; it is
    # recorded but does not add a separate M4 condition.
    reasons = [key for key in M4_REASONS if not checks[key]]
    return {"skip": not reasons, "reasons": reasons, "checks": checks,
            "action_id": action.get("id"), "arm": action.get("arm"),
            "part": action.get("part"), "index": index,
            "part_seated": bool(part_seated), "held_parts": held}
