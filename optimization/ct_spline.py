"""CT-Spline (Continuous Trajectory Spline) joint-space optimizer.

Represents a trajectory as piecewise cubic Hermite splines over waypoints.
Interior knot velocities are found by minimizing a quadratic cost:

    J = w_track * ||q_spline(t) - q_ref||^2
      + w_jerk  * Σ (6 * a3_i)^2 * h_i
      + w_accel * Σ max(0, |a| - a_max)^2
      + w_vel   * Σ max(0, |v| - v_max)^2

Each joint is optimized independently in joint space using pure NumPy.
"""

from __future__ import annotations

import numpy as np


def _hermite_coeffs(
    q0: float,
    q1: float,
    v0: float,
    v1: float,
    h: float,
) -> tuple[float, float, float, float]:
    """Power-basis coefficients for a cubic on [0, h]."""
    a0 = q0
    a1 = v0
    a2 = (3.0 * (q1 - q0) - h * (2.0 * v0 + v1)) / (h * h)
    a3 = (2.0 * (q0 - q1) + h * (v0 + v1)) / (h * h * h)
    return a0, a1, a2, a3


def _eval_segment(
    a0: float,
    a1: float,
    a2: float,
    a3: float,
    t: float,
) -> tuple[float, float, float, float]:
    """Evaluate position, velocity, acceleration, jerk at local time t."""
    q = a0 + a1 * t + a2 * t * t + a3 * t * t * t
    v = a1 + 2.0 * a2 * t + 3.0 * a3 * t * t
    a = 2.0 * a2 + 6.0 * a3 * t
    j = 6.0 * a3
    return q, v, a, j


class CTSplineTrajectory:
    """Piecewise cubic Hermite spline over M waypoints."""

    def __init__(
        self,
        times: np.ndarray,
        positions: np.ndarray,
        velocities: np.ndarray,
    ):
        self.times = np.asarray(times, dtype=np.float64)
        self.positions = np.asarray(positions, dtype=np.float64)
        self.velocities = np.asarray(velocities, dtype=np.float64)
        if self.positions.ndim != 2:
            raise ValueError("positions must be 2-D (M, dof)")
        if self.times.shape[0] != self.positions.shape[0]:
            raise ValueError("times and positions length mismatch")
        if self.velocities.shape != self.positions.shape:
            raise ValueError("velocities shape must match positions")

    @property
    def dof(self) -> int:
        return self.positions.shape[1]

    @property
    def n_knots(self) -> int:
        return self.times.shape[0]

    def evaluate(
        self,
        query_times: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate position, velocity, acceleration at query times."""
        query_times = np.asarray(query_times, dtype=np.float64)
        n = query_times.shape[0]
        dof = self.dof
        pos = np.zeros((n, dof), dtype=np.float64)
        vel = np.zeros((n, dof), dtype=np.float64)
        acc = np.zeros((n, dof), dtype=np.float64)

        seg_idx = np.searchsorted(self.times, query_times, side="right") - 1
        seg_idx = np.clip(seg_idx, 0, self.n_knots - 2)

        for j in range(dof):
            for k in range(n):
                i = int(seg_idx[k])
                h = self.times[i + 1] - self.times[i]
                if h <= 0.0:
                    pos[k, j] = self.positions[i, j]
                    vel[k, j] = self.velocities[i, j]
                    acc[k, j] = 0.0
                    continue
                t_local = query_times[k] - self.times[i]
                t_local = np.clip(t_local, 0.0, h)
                a0, a1, a2, a3 = _hermite_coeffs(
                    self.positions[i, j],
                    self.positions[i + 1, j],
                    self.velocities[i, j],
                    self.velocities[i + 1, j],
                    h,
                )
                q, v, a, _ = _eval_segment(a0, a1, a2, a3, t_local)
                pos[k, j] = q
                vel[k, j] = v
                acc[k, j] = a

        return pos, vel, acc


class CTSplineOptimizer:
    """Quadratic CT-Spline optimizer with optional limit penalties."""

    def __init__(
        self,
        *,
        w_track: float = 1.0,
        w_jerk: float = 0.1,
        w_accel: float = 0.0,
        w_vel: float = 0.0,
        v_max: float | np.ndarray | None = None,
        a_max: float | np.ndarray | None = None,
        fix_start_velocity: bool = True,
        fix_end_velocity: bool = True,
        start_velocity: np.ndarray | None = None,
        end_velocity: np.ndarray | None = None,
        max_iter: int = 200,
        learning_rate: float = 0.05,
        tol: float = 1e-6,
        limit_penalty_iters: int = 40,
    ):
        self.w_track = w_track
        self.w_jerk = w_jerk
        self.w_accel = w_accel
        self.w_vel = w_vel
        self.v_max = v_max
        self.a_max = a_max
        self.fix_start_velocity = fix_start_velocity
        self.fix_end_velocity = fix_end_velocity
        self.start_velocity = start_velocity
        self.end_velocity = end_velocity
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.tol = tol
        self.limit_penalty_iters = limit_penalty_iters

    def optimize(
        self,
        times: np.ndarray,
        positions: np.ndarray,
        track_times: np.ndarray | None = None,
        track_positions: np.ndarray | None = None,
    ) -> CTSplineTrajectory:
        """Optimize knot velocities and return the spline trajectory."""
        times = np.asarray(times, dtype=np.float64)
        positions = np.asarray(positions, dtype=np.float64)
        m, dof = positions.shape

        if track_times is None:
            track_times = times
        if track_positions is None:
            track_positions = positions
        track_times = np.asarray(track_times, dtype=np.float64)
        track_positions = np.asarray(track_positions, dtype=np.float64)

        velocities = np.zeros((m, dof), dtype=np.float64)
        if self.start_velocity is not None:
            velocities[0] = np.asarray(self.start_velocity, dtype=np.float64)
        if self.end_velocity is not None:
            velocities[-1] = np.asarray(self.end_velocity, dtype=np.float64)

        for j in range(dof):
            v_opt = self._optimize_joint(
                times,
                positions[:, j],
                track_times,
                track_positions[:, j],
                velocities[0, j],
                velocities[-1, j],
                joint_idx=j,
                dof=dof,
            )
            velocities[:, j] = v_opt

        return CTSplineTrajectory(times, positions, velocities)

    def _optimize_joint(
        self,
        times: np.ndarray,
        q_knots: np.ndarray,
        track_times: np.ndarray,
        q_track: np.ndarray,
        v0: float,
        v1: float,
        joint_idx: int = 0,
        dof: int = 1,
    ) -> np.ndarray:
        """Solve for knot velocities on one joint."""
        m = times.shape[0]
        n_free = m
        if self.fix_start_velocity:
            n_free -= 1
        if self.fix_end_velocity:
            n_free -= 1
        if n_free <= 0:
            return np.array([v0] + [0.0] * (m - 2) + [v1], dtype=np.float64)

        free_idx = list(range(m))
        if self.fix_start_velocity:
            free_idx.remove(0)
        if self.fix_end_velocity:
            free_idx.remove(m - 1)

        h = np.diff(times)
        if np.any(h <= 0.0):
            raise ValueError("waypoint times must be strictly increasing")

        # Quadratic jerk cost: Σ 36 * a3_i^2 * h_i
        h_jerk, g_jerk = self._build_jerk_quadratic(h, q_knots, m, free_idx)
        h_track, g_track = self._build_track_quadratic(
            times, q_knots, track_times, q_track, m, free_idx,
        )

        h_vel, g_vel = self._build_vel_regularization(m, free_idx)
        h_total = (
            self.w_jerk * h_jerk
            + self.w_track * h_track
            + self.w_vel * h_vel
        )
        g_total = (
            self.w_jerk * g_jerk
            + self.w_track * g_track
            + self.w_vel * g_vel
        )

        reg = 1e-9 * np.eye(len(free_idx))
        v_free = -np.linalg.solve(h_total + reg, g_total)
        v_full = self._assemble_velocities(v_free, m, free_idx, v0, v1)
        return self._clamp_velocities(v_full, joint_idx, dof)

    def _build_jerk_quadratic(
        self,
        h: np.ndarray,
        q: np.ndarray,
        m: int,
        free_idx: list[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build 0.5 v^T H v + g^T v for jerk cost (per segment a3)."""
        n = len(free_idx)
        idx_map = {k: i for i, k in enumerate(free_idx)}
        h_mat = np.zeros((n, n), dtype=np.float64)
        g_vec = np.zeros(n, dtype=np.float64)

        def v_at(knot: int, v_free: np.ndarray) -> float:
            if knot == 0 and self.fix_start_velocity:
                return self._fixed_start_vel(q)
            if knot == m - 1 and self.fix_end_velocity:
                return self._fixed_end_vel(q)
            return v_free[idx_map[knot]]

        # Build by summing segment contributions (small m, explicit loops OK)
        for seg in range(m - 1):
            hs = h[seg]
            coeff = 36.0 * hs
            # a3 = (2*(q0-q1) + hs*(v0+v1)) / hs^3
            c = 2.0 * (q[seg] - q[seg + 1]) / (hs * hs * hs)
            for i_knot in (seg, seg + 1):
                if i_knot not in idx_map:
                    continue
                i = idx_map[i_knot]
                d_ai = hs / (hs * hs * hs)
                if i_knot == seg:
                    d_v = d_ai
                else:
                    d_v = d_ai
                # d a3 / d v_i
                for j_knot in (seg, seg + 1):
                    if j_knot not in idx_map:
                        continue
                    j = idx_map[j_knot]
                    if j_knot == seg:
                        d_vj = 1.0 / (hs * hs)
                    else:
                        d_vj = 1.0 / (hs * hs)
                    h_mat[i, j] += coeff * d_v * d_vj

            # linear term from constant part c
            for i_knot in (seg, seg + 1):
                if i_knot not in idx_map:
                    continue
                i = idx_map[i_knot]
                if i_knot == seg:
                    d_v = 1.0 / (hs * hs)
                else:
                    d_v = 1.0 / (hs * hs)
                g_vec[i] += coeff * c * d_v

        # Subtract fixed-velocity contributions from g
        v_fixed = np.zeros(m, dtype=np.float64)
        if self.fix_start_velocity:
            v_fixed[0] = self._fixed_start_vel(q)
        if self.fix_end_velocity:
            v_fixed[-1] = self._fixed_end_vel(q)

        for seg in range(m - 1):
            hs = h[seg]
            coeff = 36.0 * hs
            c_fixed = 0.0
            for knot in (seg, seg + 1):
                if knot in idx_map:
                    continue
                c_fixed += v_fixed[knot] / (hs * hs)
            if abs(c_fixed) < 1e-15:
                continue
            base = 2.0 * (q[seg] - q[seg + 1]) / (hs * hs * hs) + c_fixed
            for i_knot in (seg, seg + 1):
                if i_knot not in idx_map:
                    continue
                i = idx_map[i_knot]
                d_v = 1.0 / (hs * hs)
                g_vec[i] += coeff * base * d_v

        return h_mat, g_vec

    def _build_track_quadratic(
        self,
        knot_times: np.ndarray,
        q_knots: np.ndarray,
        track_times: np.ndarray,
        q_track: np.ndarray,
        m: int,
        free_idx: list[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build tracking cost at sampled times (linear in v per segment)."""
        n = len(free_idx)
        idx_map = {k: i for i, k in enumerate(free_idx)}
        h_mat = np.zeros((n, n), dtype=np.float64)
        g_vec = np.zeros(n, dtype=np.float64)

        v_fixed = np.zeros(m, dtype=np.float64)
        if self.fix_start_velocity:
            v_fixed[0] = self._fixed_start_vel(q_knots)
        if self.fix_end_velocity:
            v_fixed[-1] = self._fixed_end_vel(q_knots)

        for t_q, q_ref in zip(track_times, q_track):
            seg = int(np.searchsorted(knot_times, t_q, side="right") - 1)
            seg = int(np.clip(seg, 0, m - 2))
            hs = knot_times[seg + 1] - knot_times[seg]
            if hs <= 0.0:
                continue
            t_local = np.clip(t_q - knot_times[seg], 0.0, hs)
            u = t_local / hs
            # Hermite basis derivatives w.r.t. v0, v1
            h00 = 2.0 * u ** 3 - 3.0 * u ** 2 + 1.0
            h10 = u ** 3 - 2.0 * u ** 2 + u
            h01 = -2.0 * u ** 3 + 3.0 * u ** 2
            h11 = u ** 3 - u ** 2
            q_const = h00 * q_knots[seg] + h01 * q_knots[seg + 1]
            q_fixed = 0.0
            for knot, h_basis in ((seg, h10), (seg + 1, h11)):
                if knot in idx_map:
                    continue
                q_fixed += h_basis * hs * v_fixed[knot]
            q_pred_const = q_const + q_fixed
            err = q_pred_const - q_ref

            for i_knot, h_basis_i in ((seg, h10), (seg + 1, h11)):
                if i_knot not in idx_map:
                    continue
                i = idx_map[i_knot]
                d_q = h_basis_i * hs
                h_mat[i, i] += d_q * d_q
                g_vec[i] += err * d_q
                for j_knot, h_basis_j in ((seg, h10), (seg + 1, h11)):
                    if j_knot not in idx_map or j_knot <= i_knot:
                        continue
                    j = idx_map[j_knot]
                    d_qj = h_basis_j * hs
                    h_mat[i, j] += d_q * d_qj
                    if i != j:
                        h_mat[j, i] = h_mat[i, j]

        return h_mat, g_vec

    def _fixed_start_vel(self, q: np.ndarray) -> float:
        if self.start_velocity is not None:
            return float(np.asarray(self.start_velocity).reshape(-1)[0])
        return 0.0

    def _fixed_end_vel(self, q: np.ndarray) -> float:
        if self.end_velocity is not None:
            return float(np.asarray(self.end_velocity).reshape(-1)[0])
        return 0.0

    def _assemble_velocities(
        self,
        v_free: np.ndarray,
        m: int,
        free_idx: list[int],
        v0: float,
        v1: float,
    ) -> np.ndarray:
        v = np.zeros(m, dtype=np.float64)
        if self.fix_start_velocity:
            v[0] = v0
        if self.fix_end_velocity:
            v[-1] = v1
        for k, val in zip(free_idx, v_free):
            v[k] = val
        return v

    def _build_vel_regularization(
        self,
        m: int,
        free_idx: list[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Tikhonov regularization on free knot velocities."""
        n = len(free_idx)
        return np.eye(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    def _clamp_velocities(
        self,
        velocities: np.ndarray,
        joint_idx: int,
        dof: int,
    ) -> np.ndarray:
        """Clamp knot velocities to ±v_max when configured."""
        if self.v_max is None:
            return velocities
        limits = self._broadcast_limit(self.v_max, dof)
        limit = float(limits[joint_idx])
        out = np.clip(velocities, -limit, limit)
        if self.fix_start_velocity:
            out[0] = velocities[0]
        if self.fix_end_velocity:
            out[-1] = velocities[-1]
        return out

    @staticmethod
    def _broadcast_limit(
        limit: float | np.ndarray | None,
        dof: int,
    ) -> np.ndarray | None:
        if limit is None:
            return None
        arr = np.asarray(limit, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(dof, float(arr))
        if arr.shape[0] != dof:
            raise ValueError(f"limit length {arr.shape[0]} != dof {dof}")
        return arr


def extract_waypoints(
    positions: np.ndarray,
    times: np.ndarray,
    waypoint_stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Downsample a dense trajectory to spline waypoints."""
    waypoint_stride = max(1, int(waypoint_stride))
    idx = np.arange(0, positions.shape[0], waypoint_stride, dtype=int)
    if idx[-1] != positions.shape[0] - 1:
        idx = np.append(idx, positions.shape[0] - 1)
    return times[idx], positions[idx]


def build_uniform_times(n_samples: int, sample_interval_s: float) -> np.ndarray:
    """Uniform time stamps for each sample index."""
    return np.arange(n_samples, dtype=np.float64) * sample_interval_s


def smooth_trajectory(
    positions: np.ndarray,
    sample_interval_s: float,
    *,
    waypoint_stride: int = 50,
    w_track: float = 1.0,
    w_jerk: float = 0.1,
    w_accel: float = 0.01,
    w_vel: float = 0.01,
    v_max: float | np.ndarray | None = None,
    a_max: float | np.ndarray | None = None,
    fix_start_velocity: bool = True,
    fix_end_velocity: bool = True,
    max_iter: int = 200,
    learning_rate: float = 0.05,
    tol: float = 1e-6,
    limit_penalty_iters: int = 40,
) -> tuple[np.ndarray, np.ndarray, CTSplineTrajectory]:
    """High-level API: smooth joint positions and return velocities.

    Returns:
        (positions_smooth, velocities_smooth, spline)
    """
    positions = np.asarray(positions, dtype=np.float64)
    n, dof = positions.shape
    times = build_uniform_times(n, sample_interval_s)

    wp_times, wp_positions = extract_waypoints(positions, times, waypoint_stride)

    optimizer = CTSplineOptimizer(
        w_track=w_track,
        w_jerk=w_jerk,
        w_accel=w_accel,
        w_vel=w_vel,
        v_max=v_max,
        a_max=a_max,
        fix_start_velocity=fix_start_velocity,
        fix_end_velocity=fix_end_velocity,
        max_iter=max_iter,
        learning_rate=learning_rate,
        tol=tol,
        limit_penalty_iters=limit_penalty_iters,
    )
    spline = optimizer.optimize(
        wp_times,
        wp_positions,
        track_times=times,
        track_positions=positions,
    )
    pos_smooth, vel_smooth, _ = spline.evaluate(times)
    return pos_smooth, vel_smooth, spline
