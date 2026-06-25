"""Forward and inverse kinematics for the Archer Y6 arm.

Wraps the hex_dynamic compiled library.  The end-effector is ``joint_6``
(``data.oMi[6]``) when ``end_pose`` is None; otherwise it is the last joint
frame composed with the tool offset ``[x, y, z, qw, qx, qy, qz]``.
"""

import numpy as np
import hex_dynamic as hd

from common.math_utils import angle_norm, part2trans, rot2quat


class Kinematics:
    """Kinematics solver for a given URDF model."""

    def __init__(
        self,
        model_path: str,
        end_effector_name: str = "joint_6",
        end_pose: np.ndarray | None = None,
        gravity: np.ndarray | list | None = None,
    ):
        gravity_arr = np.asarray(
            gravity if gravity is not None else [0.0, 0.0, -9.81],
            dtype=np.float64,
        )
        self.model = hd.parse_urdf_file(model_path)
        self.data = self.model.createData()
        self.lower_limit = np.asarray(self.model.lowerPositionLimit, dtype=np.float64)
        self.upper_limit = np.asarray(self.model.upperPositionLimit, dtype=np.float64)
        self.ee_oMi_index = self.model.njoints - 1
        self.end_pose = (
            np.asarray(end_pose, dtype=np.float64) if end_pose is not None else None
        )
        self.dyn = hd.DynUtil(
            model_path,
            end_effector_name,
            gravity=gravity_arr,
            end_pose=self.end_pose,
        )

    def forward_kinematics(self, q: np.ndarray) -> tuple:
        """Compute forward kinematics for the given joint angles.

        Args:
            q: (6,) joint angles in radians.

        Returns:
            (pos, quat) where pos is (3,) and quat is (4,) [w, x, y, z].
        """
        hd.forwardKinematics(self.model, self.data, q)
        H = self.data.oMi[self.ee_oMi_index].homogeneous
        if self.end_pose is not None:
            H = H @ part2trans(self.end_pose[:3], self.end_pose[3:])
        pos = H[:3, 3].copy()
        quat = rot2quat(H[:3, :3])
        return pos, quat

    def inverse_kinematics(
        self,
        target_pose: np.ndarray,
        start_q: np.ndarray,
        eps: float = 1e-3,
        **_ignored,
    ) -> tuple:
        """Analytic inverse kinematics for archer_y6 via DynUtil.

        Args:
            target_pose: 7-element array [x, y, z, qw, qx, qy, qz].
            start_q:  (6,) joint angles used for multi-solution branch selection.
            eps:      Numerical stability threshold.

        Returns:
            (q, success, iterations) where q is the (6,) joint angles,
            success is a bool, and iterations is always 1 for analytic IK.
        """
        success, q = self.dyn.inverseKinematicsAnalyticArcherY6(
            np.asarray(target_pose, dtype=np.float64),
            np.asarray(start_q, dtype=np.float64),
            eps,
        )
        return angle_norm(np.asarray(q, dtype=np.float64)), bool(success), 1
