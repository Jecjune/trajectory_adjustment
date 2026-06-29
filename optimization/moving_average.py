"""Simple sliding-window weighted moving average for joint trajectories."""

from __future__ import annotations

import numpy as np


def triangular_weights(window: int) -> np.ndarray:
    """Symmetric triangular kernel (center sample has the largest weight)."""
    window = max(1, int(window))
    if window == 1:
        return np.array([1.0], dtype=np.float64)
    weights = np.bartlett(window).astype(np.float64)
    return weights / np.sum(weights)


def weighted_moving_average(
    positions: np.ndarray,
    window: int,
    *,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth joint positions with a per-joint weighted moving average.

    Edge frames use the same kernel with edge padding so the output length
    matches the input.
    """
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2:
        raise ValueError("positions must be 2-D (N, dof)")

    kernel = (
        np.asarray(weights, dtype=np.float64)
        if weights is not None
        else triangular_weights(window)
    )
    if kernel.ndim != 1 or kernel.size < 1:
        raise ValueError("weights must be a 1-D array")
    if not np.isclose(np.sum(kernel), 1.0, atol=1e-9):
        kernel = kernel / np.sum(kernel)

    n, dof = positions.shape
    k = kernel.size
    pad_left = (k - 1) // 2
    pad_right = k // 2
    out = np.empty_like(positions)
    for j in range(dof):
        padded = np.pad(positions[:, j], (pad_left, pad_right), mode="edge")
        out[:, j] = np.convolve(padded, kernel, mode="valid")
    return out


def _central_diff(values: np.ndarray, dt: float) -> np.ndarray:
    """First derivative with central differences and one-sided edges."""
    values = np.asarray(values, dtype=np.float64)
    n = values.shape[0]
    out = np.empty_like(values)
    if n == 1:
        out[0] = 0.0
        return out
    out[0] = (values[1] - values[0]) / dt
    out[-1] = (values[-1] - values[-2]) / dt
    if n > 2:
        out[1:-1] = (values[2:] - values[:-2]) / (2.0 * dt)
    return out


def smooth_trajectory(
    positions: np.ndarray,
    sample_interval_s: float,
    *,
    window: int = 11,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth positions and derive velocity / acceleration by differentiation.

    Returns:
        (positions_smooth, velocities_smooth, accelerations_smooth)
    """
    positions = np.asarray(positions, dtype=np.float64)
    dt = float(sample_interval_s)
    if dt <= 0.0:
        raise ValueError("sample_interval_s must be positive")

    pos_smooth = weighted_moving_average(positions, window, weights=weights)
    vel_smooth = _central_diff(pos_smooth, dt)
    acc_smooth = _central_diff(vel_smooth, dt)
    return pos_smooth, vel_smooth, acc_smooth
