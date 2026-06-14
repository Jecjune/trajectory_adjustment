"""Forward and inverse kinematics for the Archer Y6 arm.

Wraps the hex_dynamic compiled library.  The end-effector is defined as the
origin of ``joint_6`` (frame ID 12, which is ``data.oMi[6]``).
"""

import numpy as np
import hex_dynamic as hd

from math_utils import angle_norm, part2trans, rot2quat, trans2se3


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

    def inverse_kinematics_translated(
        self,
        pos_orig: np.ndarray,
        quat: np.ndarray,
        offset: np.ndarray,
        start_q: np.ndarray,
        *,
        degrade: bool = True,
        degrade_steps: int = 12,
        **ik_kwargs,
    ) -> tuple[np.ndarray, bool, float, int, bool]:
        """Solve IK for a translated end-effector pose with optional degradation.

        When the full offset target is unreachable, search along the segment
        from ``pos_orig`` to ``pos_orig + offset`` for the farthest point that
        IK can still converge on (similar to workspace clamping in the Rust
        analytic solver).

        Returns:
            (q, full_success, offset_scale, iterations, ik_ok)
            - full_success: True if the full offset was achieved.
            - offset_scale: fraction of offset applied in [0, 1].
            - ik_ok: True if IK converged at the chosen offset scale.
        """
        offset = np.asarray(offset, dtype=np.float64)
        pos_orig = np.asarray(pos_orig, dtype=np.float64)

        def _solve_at_scale(scale: float) -> tuple[np.ndarray, bool, int]:
            target = part2trans(pos_orig + scale * offset, quat)
            return self.inverse_kinematics(target, start_q, **ik_kwargs)

        q, ok, iters = _solve_at_scale(1.0)
        if ok:
            return q, True, 1.0, iters, True

        if not degrade or np.linalg.norm(offset) < 1e-12:
            return q, False, 1.0, iters, False

        # Binary search: scale=0 is the original pose (always reachable).
        lo, hi = 0.0, 1.0
        best_q, best_iters = start_q.astype(np.float64).copy(), 0
        for _ in range(degrade_steps):
            mid = 0.5 * (lo + hi)
            q_mid, ok_mid, it_mid = _solve_at_scale(mid)
            if ok_mid:
                lo = mid
                best_q, best_iters = q_mid, it_mid
            else:
                hi = mid

        q_final, ok_final, it_final = _solve_at_scale(lo)
        if ok_final:
            best_q, best_iters = q_final, it_final
        elif lo > 0.0:
            q_final, ok_final, it_final = _solve_at_scale(0.0)
            best_q, best_iters, lo = q_final, it_final, 0.0

        full_success = ok_final and lo >= 1.0 - 1e-6
        return best_q, full_success, lo, best_iters, ok_final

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
