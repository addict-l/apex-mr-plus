"""Compute translation and angular errors for calibrated TCP poses."""
import numpy as np
from scipy.spatial.transform import Rotation


class CalibratedChain:
    @staticmethod
    def pose_error(actual, desired):
        return (float(np.linalg.norm(actual[:3, 3]-desired[:3, 3])),
                float(Rotation.from_matrix(desired[:3, :3] @ actual[:3, :3].T).magnitude()))
