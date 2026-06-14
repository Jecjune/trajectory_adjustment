"""Self-contained math utilities for kinematics and SE(3) operations.

Replaces hex_robo_utils.math_utils so the pipeline has no external
dependency beyond numpy and hex_dynamic.
"""

import numpy as np


def hat(v: np.ndarray) -> np.ndarray:
    """Convert a 3-vector to a 3x3 skew-symmetric matrix."""
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


def angle_norm(q: np.ndarray) -> np.ndarray:
    """Normalize joint angles to [-pi, pi]."""
    return (q + np.pi) % (2 * np.pi) - np.pi


def quat2rot(q: np.ndarray) -> np.ndarray:
    """Convert a quaternion [w, x, y, z] to a 3x3 rotation matrix.

    Uses the Hamilton convention (w is the scalar part).
    """
    w, x, y, z = q[0], q[1], q[2], q[3]
    R = np.empty((3, 3))
    R[0, 0] = 1 - 2 * (y * y + z * z)
    R[0, 1] = 2 * (x * y - w * z)
    R[0, 2] = 2 * (x * z + w * y)
    R[1, 0] = 2 * (x * y + w * z)
    R[1, 1] = 1 - 2 * (x * x + z * z)
    R[1, 2] = 2 * (y * z - w * x)
    R[2, 0] = 2 * (x * z - w * y)
    R[2, 1] = 2 * (y * z + w * x)
    R[2, 2] = 1 - 2 * (x * x + y * y)
    return R


def rot2quat(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a quaternion [w, x, y, z]."""
    tr = np.trace(R)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    return np.array([w, x, y, z])


def part2trans(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """Build a 4x4 homogeneous transform from a position and quaternion.

    Args:
        pos: (3,) position vector.
        quat: (4,) quaternion [w, x, y, z].

    Returns:
        4x4 homogeneous matrix.
    """
    T = np.eye(4)
    T[:3, :3] = quat2rot(quat)
    T[:3, 3] = pos
    return T


def trans2part(T: np.ndarray) -> tuple:
    """Decompose a 4x4 homogeneous transform into position and quaternion.

    Returns:
        (pos, quat) where pos is (3,) and quat is (4,) [w, x, y, z].
    """
    pos = T[:3, 3].copy()
    quat = rot2quat(T[:3, :3])
    return pos, quat


def trans_inv(T: np.ndarray) -> np.ndarray:
    """Invert a 4x4 homogeneous transform efficiently."""
    R = T[:3, :3]
    t = T[:3, 3]
    Tinv = np.eye(4)
    Tinv[:3, :3] = R.T
    Tinv[:3, 3] = -R.T @ t
    return Tinv


def _rot_log(R: np.ndarray) -> np.ndarray:
    """Logarithm of a 3x3 rotation matrix, returning a 3-vector.

    The result is the axis-angle representation: norm is the angle,
    direction is the axis.
    """
    tr = np.clip((np.trace(R) - 1) / 2, -1, 1)
    theta = np.arccos(tr)

    if np.abs(theta) < 1e-12:
        return np.zeros(3)

    if np.abs(theta - np.pi) < 1e-8:
        # 180-degree case: find eigenvector
        A = R + np.eye(3)
        # Find a non-zero column
        for i in range(3):
            v = A[:, i]
            if np.linalg.norm(v) > 1e-8:
                w = v / np.linalg.norm(v)
                return theta * w
        return np.zeros(3)

    w_hat = (R - R.T) / (2 * np.sin(theta))
    w = np.array([w_hat[2, 1], w_hat[0, 2], w_hat[1, 0]])
    return theta * w


def trans2se3(T: np.ndarray) -> np.ndarray:
    """Convert a 4x4 homogeneous transform to a 6D se3 twist vector.

    Returns:
        se3 vector (6,) = [p; log(R)], where log(R) is axis-angle.
    """
    p = T[:3, 3].copy()
    omega = _rot_log(T[:3, :3])
    return np.concatenate([p, omega])
