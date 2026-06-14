"""Forward and inverse kinematics for the Archer Y6 arm.

Wraps the hex_dynamic compiled library.  The end-effector is defined as the
origin of ``joint_6`` (frame ID 12, which is ``data.oMi[6]``).
"""

import numpy as np
import hex_dynamic as hd

from math_utils import angle_norm, rot2quat, trans2se3


class Kinematics:
    """Kinematics solver for a given URDF model."""

    def __init__(self, model_path: str):
        self.model = hd.parse_urdf_file(model_path)
        self.data = self.model.createData()
        self.lower_limit = np.asarray(self.model.lowerPositionLimit, dtype=np.float64)
        self.upper_limit = np.asarray(self.model.upperPositionLimit, dtype=np.float64)
        # End-effector: joint_6 origin
        self.ee_frame_id = self.model.getFrameId("joint_6")   # 12
        self.ee_oMi_index = 6                                 # oMi index

    def forward_kinematics(self, q: np.ndarray) -> tuple:
        """Compute forward kinematics for the given joint angles.

        Args:
            q: (6,) joint angles in radians.

        Returns:
            (pos, quat) where pos is (3,) and quat is (4,) [w, x, y, z].
        """
        hd.forwardKinematics(self.model, self.data, q)
        H = self.data.oMi[self.ee_oMi_index].homogeneous
        pos = H[:3, 3].copy()
        quat = rot2quat(H[:3, :3])
        return pos, quat

    def inverse_kinematics(
        self,
        target_pose: np.ndarray,
        start_q: np.ndarray,
        dt: float = 1e-1,
        exit_eps: float = 1e-3,
        feasible_eps: float = 1e-2,
        damp: float = 1e-12,
        max_iter: int = 300,
        pinv_dt: float = 0.1,
    ) -> tuple:
        """Numerical inverse kinematics using damped least squares.

        Falls back to a joint-Jacobian pseudoinverse solver (as in
        ``hexdynutil.py``) when the primary solver does not converge.

        Args:
            target_pose: 4x4 homogeneous matrix representing the desired
                         end-effector pose.
            start_q:  (6,) initial guess for the joint angles.
            dt:       Step scale for the joint update.
            exit_eps: Convergence threshold on the se3 error norm.
            feasible_eps: Threshold below which the solution is considered
                          feasible even if not fully converged.
            damp:     Damping factor for least squares / pseudoinverse.
            max_iter: Maximum number of solver iterations.

        Returns:
            (q, success, iterations) where q is the (6,) joint angles,
            success is a bool, and iterations is the number of iterations used.
        """
        q, success, iters = self._inverse_kinematics_dls(
            target_pose, start_q, dt, exit_eps, feasible_eps, damp, max_iter,
        )
        if success:
            return q, True, iters

        q_fb, success_fb, iters_fb = self._inverse_kinematics_pinv(
            target_pose, start_q, pinv_dt, exit_eps, feasible_eps, damp, max_iter,
        )
        if success_fb:
            return q_fb, True, iters + iters_fb
        return q_fb, False, iters + iters_fb

    def _body_frame_error(self, q: np.ndarray, target_pose: np.ndarray) -> np.ndarray:
        hd.forwardKinematics(self.model, self.data, q)
        current_H = self.data.oMi[self.ee_oMi_index].homogeneous
        T_err_body = np.linalg.inv(current_H) @ target_pose
        return trans2se3(T_err_body)

    def _inverse_kinematics_dls(
        self,
        target_pose: np.ndarray,
        start_q: np.ndarray,
        dt: float,
        exit_eps: float,
        feasible_eps: float,
        damp: float,
        max_iter: int,
    ) -> tuple:
        q = start_q.astype(np.float64).copy()

        for it in range(max_iter):
            error_body = self._body_frame_error(q, target_pose)
            err_norm = float(np.linalg.norm(error_body))
            if err_norm < exit_eps:
                return q, True, it + 1

            hd.computeJointJacobians(self.model, self.data, q)
            J = hd.getFrameJacobian(
                self.model, self.data, self.ee_frame_id, hd.ReferenceFrame.LOCAL
            )
            J = np.asarray(J, dtype=np.float64)

            # Damped least squares: dq = J^T (J J^T + λ² I)^{-1} err
            λ2 = damp * damp
            A = J @ J.T + λ2 * np.eye(6)
            b = error_body
            try:
                dq = J.T @ np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                dq = J.T @ np.linalg.lstsq(A, b, rcond=None)[0]

            q = q + dt * dq.flatten()
            q = angle_norm(q)

        final_err = float(np.linalg.norm(self._body_frame_error(q, target_pose)))
        return q, final_err < feasible_eps, max_iter

    def _inverse_kinematics_pinv(
        self,
        target_pose: np.ndarray,
        start_q: np.ndarray,
        dt: float,
        exit_eps: float,
        feasible_eps: float,
        damp: float,
        max_iter: int,
    ) -> tuple:
        q = start_q.astype(np.float64).copy()

        for it in range(max_iter):
            error_body = self._body_frame_error(q, target_pose)
            err_norm = float(np.linalg.norm(error_body))
            if err_norm < exit_eps:
                return q, True, it + 1

            J = hd.computeJointJacobian(
                self.model, self.data, q, self.ee_oMi_index,
            )
            J = np.asarray(J, dtype=np.float64)
            dq = np.linalg.pinv(J, rcond=damp) @ error_body
            q = hd.integrate(self.model, q, (dt * dq).flatten())
            q = angle_norm(q)

        final_err = float(np.linalg.norm(self._body_frame_error(q, target_pose)))
        return q, final_err < feasible_eps, max_iter
