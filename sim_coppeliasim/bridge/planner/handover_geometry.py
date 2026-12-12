"""Check brick geometry and inter-arm clearance at handoff."""
import numpy as np
from lego_grasp_model import PIER_DIMS_M, matrix


class Rejected(RuntimeError):
    def __init__(self, reason, evidence=None):
        super().__init__(reason)
        self.reason = reason
        self.evidence = evidence or {}


def require_gate(condition, reason, **receipt):
    if not condition:
        raise Rejected(reason, receipt)


def h(ref):
    return int(ref["handle"] if isinstance(ref, dict) else ref)


def part_sizes(world, part, dimensions=PIER_DIMS_M):
    mesh = world.sim.getShapeMesh(h(world.parts[part]))
    vertex = np.asarray(mesh[0], dtype=float).reshape(-1, 3)
    handle = h(world.parts[part])
    observed = np.ptp(vertex @ matrix(world.sim.getObjectMatrix(handle, -1))[:3, :3].T, axis=0)
    require_gate(np.all(np.abs(observed[:2]-dimensions[:2]) <= .0001),
            "brick width disagrees with the registered nominal piece", observed=observed.tolist())
    return float(observed[0]), float(observed[1]), float(dimensions[2])


def collect(sim, shapes):
    collection = sim.createCollection(1)
    for role in shapes:
        handle = h(role)
        if sim.getObjectSpecialProperty(handle) & sim.objectspecialproperty_collidable:
            sim.addItemToCollection(collection, sim.handle_single, handle, 0)
    return collection


def interarm(world):
    sim = world.sim
    first, second = (collect(sim, world.arms[side]["shapes"]) for side in ("A", "B"))
    try:
        hit = sim.checkCollision(first, second)
        clearance = sim.checkDistance(first, second, .100)
        gap = float(clearance[1][6]) if clearance[0] else .100
        pair = [sim.getObjectAlias(x) for x in clearance[2]] if clearance[0] else None
        return {"ok": not hit[0] and gap > 0., "minimum_distance_m": gap,
                "exact": bool(clearance[0]), "pair": pair}
    finally:
        sim.destroyCollection(first)
        sim.destroyCollection(second)
