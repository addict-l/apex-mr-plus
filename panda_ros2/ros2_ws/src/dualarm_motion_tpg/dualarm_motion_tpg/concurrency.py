"""Sufficient geometric certificate for independent phases of two motion nodes."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pinocchio as pin
from ament_index_python.packages import get_package_share_directory

from .motion import DT, V_MAX, copy_state


@lru_cache(maxsize=1)
def _workcell():
    # This is the same expanded dual Panda model used by Compiler's native geometry.
    urdf = str(Path(get_package_share_directory("dualarm_geometry_cpp")) / "models" / "dual.urdf")
    model = pin.buildModelFromUrdf(urdf)
    meshes = pin.buildGeomFromUrdf(model, urdf, pin.GeometryType.COLLISION,
                                   package_dirs=["/opt/ros/humble/share"])
    for mesh in meshes.geometryObjects:
        mesh.geometry.computeLocalAABB()
    return model, meshes


def _sweep(arm, samples, state, objects):
    model, meshes = _workcell()
    data = model.createData()
    prefix = arm + "_panda_"
    joints = [model.getJointId(prefix + "joint" + str(n)) for n in range(1, 8)]
    indices = [model.joints[j].idx_q for j in joints]
    q = pin.neutral(model)
    opening = getattr(state, arm + "_finger")
    for n in (1, 2):
        q[model.joints[model.getJointId(prefix + "finger_joint" + str(n))].idx_q] = opening

    bodies = []

    def body(parent, placement, low, high):
        center = (low + high) / 2
        half = (high - low) / 2
        # Bound the radius about each ancestor using link lengths (triangle
        # inequality). A rotation of d radians moves every point by at most R*d.
        radii = np.zeros(7)
        radius = np.linalg.norm(placement.translation) + np.linalg.norm(abs(center) + half)
        joint = parent
        while joint:
            if joint in joints:
                radii[joints.index(joint)] = radius
            else:
                # Finger displacement is constant throughout this motion node.
                radius += abs(opening)
            radius += np.linalg.norm(model.jointPlacements[joint].translation)
            joint = model.parents[joint]
        bodies.append((parent, placement, center, half, radii))

    for mesh in meshes.geometryObjects:
        if model.frames[mesh.parentFrame].name.startswith(prefix):
            aabb = mesh.geometry.aabb_local
            body(mesh.parentJoint, mesh.placement, aabb.min_, aabb.max_)
    tcp = model.frames[model.getFrameId(prefix + "hand_tcp")]
    for obj in objects:
        if obj.attached_arm == arm:
            relative = pin.SE3(obj.pose[:3, :3], obj.pose[:3, 3])
            half = np.asarray(obj.size) / 2
            body(tcp.parentJoint, tcp.placement * relative, -half, half)

    lower, upper = [], []
    for i in range(0, len(samples) - 1, 6):
        window = samples[i:i+7]
        reference = window[len(window)//2]
        # Even between saved samples an FCI-admissible joint can move at most
        # v_hard * dt/2 from its nearest sample. This includes interpolation overshoot.
        spread = np.max(abs(window - reference), axis=0) + V_MAX * (DT / 2)
        q[indices] = reference
        pin.forwardKinematics(model, data, q)
        for parent, local, center, half, radii in bodies:
            world = data.oMi[parent] * local
            mid = world.act(center)
            extent = abs(world.rotation) @ half + radii @ spread + 1e-8
            lower.append(mid - extent)
            upper.append(mid + extent)
    return np.asarray(lower), np.asarray(upper)


def can_overlap(geometry, state, first_arm, first_q_samples, second_arm, second_q_samples,
                objects, allowed=()):
    """Certify cross-arm separation for every combination of path phases.

    Inputs are complete 100 Hz FCI-audited samples from the canonical dual workcell.
    Each node must already be valid against the unchanged scene and its own arm,
    with constant finger opening and payload attachments. No cross-arm contacts
    are exempted by the certificate. Inconclusive bounds serialize the nodes.
    """
    if {first_arm, second_arm} != {"left", "right"}:
        return False
    starts = copy_state(state)
    paths = []
    for arm, positions in ((first_arm, first_q_samples), (second_arm, second_q_samples)):
        q = np.asarray(positions, dtype=float)
        if q.ndim != 2 or q.shape[1] != 7 or len(q) < 2 or not np.isfinite(q).all():
            return False
        if np.any(abs(np.diff(q, axis=0)) > DT*V_MAX + 1e-8):
            return False
        setattr(starts, arm, q[0])
        paths.append(q)
    if not geometry.inspect(starts, objects, allowed).collision_free:
        return False
    a_lo, a_hi = _sweep(first_arm, paths[0], starts, objects)
    b_lo, b_hi = _sweep(second_arm, paths[1], starts, objects)
    # Compare all sweep intervals, including trajectories with different start
    # times or execution rates. Chunk the broadcasts to bound memory usage.
    for i in range(0, len(a_lo), 32):
        separate = ((a_lo[i:i+32, None, :] > b_hi) | (a_hi[i:i+32, None, :] < b_lo)).any(axis=2)
        if not separate.all():
            return False
    return True
