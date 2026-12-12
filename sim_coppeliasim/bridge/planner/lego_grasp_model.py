"""Compute calibrated two-finger grasps for bridge piers and deck."""
import math
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
PIER_DIMS_M = (.0158, .0158, .016)
PIER_TCP_HEIGHT_M = .0087
DECK_TCP_HEIGHT_M = .002300
JAW_MIN_M = .006
JAW_MAX_M = .040


def matrix(pose):
    """Accept a Coppelia world pose, row-major 3x4, or homogeneous matrix."""
    arr = np.asarray(pose, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("pose must be finite")
    if arr.shape == (4, 4):
        return arr.copy()
    out = np.eye(4)
    if arr.shape == (3,):
        out[:3, 3] = arr
    elif arr.size == 12:
        out[:3, :] = arr.reshape(3, 4)
    elif arr.shape == (7,):
        out[:3, 3] = arr[:3]
        out[:3, :3] = Rotation.from_quat(arr[3:]).as_matrix()
    else:
        raise ValueError("unexpected pose shape")
    return out


def jaw_q(aperture_m):
    if not math.isfinite(aperture_m) or not JAW_MIN_M-1e-12 <= aperture_m <= JAW_MAX_M+1e-12:
        raise ValueError("jaw aperture is outside 6–40 mm")
    return min((JAW_MAX_M-JAW_MIN_M)/2, max(0., (aperture_m-JAW_MIN_M)/2))


def translate(transform, vector):
    out = matrix(transform)
    out[:3, 3] += np.asarray(vector, dtype=float)
    return out


def _grasp(bottom, axis, tip, offset):
    relative = np.eye(4)
    relative[:3, 0] = axis
    relative[:3, 1] = np.cross(tip, axis)
    relative[:3, 2] = tip
    relative[:3, 3] = offset
    return matrix(bottom) @ relative


def deck_grasp(bottom_pose, direction=1, height_m=DECK_TCP_HEIGHT_M):
    if direction not in (-1, 1):
        raise ValueError("jaw direction must be +1 or -1")
    return _grasp(bottom_pose, [0., direction, 0.], [0., 0., -1.],
                  [0., 0., height_m])


def pier_taker_grasp(bottom_pose, direction=1, height_m=PIER_TCP_HEIGHT_M):
    if direction not in (-1, 1):
        raise ValueError("jaw direction must be +1 or -1")
    return _grasp(bottom_pose, [direction, 0., 0.], [0., 0., -1.],
                  [0., 0., height_m])


def pier_giver_grasp(bottom_pose, tilt_deg, incline, height_m=.009, direction=1):
    """Tilt the Y-facing grasp from vertical toward the center of the table."""
    if incline not in (-1, 1) or direction not in (-1, 1) or not 45. <= tilt_deg <= 65.:
        raise ValueError("giver tilt must be 45–65 degrees with a signed direction")
    tilt = math.radians(tilt_deg)
    # Keep the tilted press shoe outboard of the studs. The actual
    # pad overlap on the sidewalls is checked from the native meshes.
    tcp_x = -incline * .005
    return _grasp(bottom_pose, [0., direction, 0.],
                  [incline * math.sin(tilt), 0., -math.cos(tilt)],
                  [tcp_x, 0., height_m])


def pose_error(expected, actual):
    a, b = matrix(expected), matrix(actual)
    return (float(np.linalg.norm(a[:3, 3]-b[:3, 3])),
            float((Rotation.from_matrix(a[:3, :3]).inv() *
                   Rotation.from_matrix(b[:3, :3])).magnitude()))


def linear_targets(start, goal, *, step_m=.001, angle_step_rad=math.radians(.5)):
    """Yield every straight TCP waypoint except the known current endpoint."""
    if not 0. < step_m <= .01 or not 0. < angle_step_rad <= .05:
        raise ValueError("sweep discretization is too coarse")
    a, b = matrix(start), matrix(goal)
    distance, angle = pose_error(a, b)
    count = max(1, math.ceil(distance/step_m), math.ceil(angle/angle_step_rad))
    rotations = Slerp([0., 1.], Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]])))
    for k in range(1, count+1):
        fraction = k/count
        sample = np.eye(4)
        sample[:3, :3] = rotations([fraction]).as_matrix()[0]
        sample[:3, 3] = a[:3, 3]+fraction*(b[:3, 3]-a[:3, 3])
        yield sample
