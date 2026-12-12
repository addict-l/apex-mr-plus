"""Generate giver and taker poses for a measured brick and handoff direction."""
import math
import numpy as np
from lego_grasp_model import matrix, pier_giver_grasp, translate


def taker_pose(bottom, inclination_deg, pad_offset_m, height_m):
    """Preserve the opposed X faces while leaning away from the Y neighbor."""
    angle = math.radians(inclination_deg)
    z = np.array([0., -math.sin(angle), -math.cos(angle)])
    x = np.array([1., 0., 0.])
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    pose[:3, 3] = [0., pad_offset_m, height_m]
    return matrix(bottom) @ pose


def giver_pose(bottom, angle_deg, incline, height_m, outboard_m):
    frame = matrix(bottom)
    tcp = pier_giver_grasp(frame, angle_deg, incline, height_m=height_m)
    return translate(tcp, -incline*(outboard_m-.005)*frame[:3, 0])
