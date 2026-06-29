"""Quantitative metrics for trajectory smoothing evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def oscillation_energy(signal: np.ndarray, dt: float) -> float:
    """RMS of second temporal difference (rad/s²); proxy for high-frequency content."""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.shape[0] < 3:
        return 0.0
    d2 = np.diff(signal, n=2, axis=0) / (dt * dt)
    return float(np.sqrt(np.mean(d2 * d2)))


@dataclass(frozen=True)
class SmoothingMetrics:
    """Metrics comparing smoothed trajectory against the raw recording."""

    window: int
    mean_abs_error: float
    max_abs_error: float
    residual_variance: float
    mean_abs_residual: float
    osc_energy_orig: float
    osc_energy_smooth: float
    osc_reduction: float
    score: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "window": self.window,
            "mean_abs_error": self.mean_abs_error,
            "max_abs_error": self.max_abs_error,
            "residual_variance": self.residual_variance,
            "mean_abs_residual": self.mean_abs_residual,
            "osc_energy_orig": self.osc_energy_orig,
            "osc_energy_smooth": self.osc_energy_smooth,
            "osc_reduction": self.osc_reduction,
            "score": self.score,
        }


def compute_smoothing_metrics(
    positions_orig: np.ndarray,
    positions_smooth: np.ndarray,
    sample_interval_s: float,
    window: int,
    *,
    max_tracking_err_rad: float,
    score_osc_weight: float = 1.0,
    score_track_weight: float = 0.5,
) -> SmoothingMetrics:
    """Aggregate per-joint statistics into a single metric bundle."""
    positions_orig = np.asarray(positions_orig, dtype=np.float64)
    positions_smooth = np.asarray(positions_smooth, dtype=np.float64)
    dt = float(sample_interval_s)
    residual = positions_smooth - positions_orig
    abs_residual = np.abs(residual)

    osc_orig = [
        oscillation_energy(positions_orig[:, j], dt)
        for j in range(positions_orig.shape[1])
    ]
    osc_smooth = [
        oscillation_energy(positions_smooth[:, j], dt)
        for j in range(positions_smooth.shape[1])
    ]
    osc_energy_orig = float(np.mean(osc_orig))
    osc_energy_smooth = float(np.mean(osc_smooth))
    if osc_energy_orig > 1e-15:
        osc_reduction = osc_energy_smooth / osc_energy_orig
    else:
        osc_reduction = 1.0

    mean_abs_error = float(np.mean(abs_residual))
    max_abs_error = float(np.max(abs_residual))
    residual_variance = float(np.mean(np.var(residual, axis=0)))
    mean_abs_residual = mean_abs_error

    # Lower is better: oscillation energy + tracking penalty if over limit
    over = max(0.0, max_abs_error - max_tracking_err_rad)
    score = (
        score_osc_weight * osc_energy_smooth
        + score_track_weight * mean_abs_error
        + 100.0 * over
    )

    return SmoothingMetrics(
        window=int(window),
        mean_abs_error=mean_abs_error,
        max_abs_error=max_abs_error,
        residual_variance=residual_variance,
        mean_abs_residual=mean_abs_residual,
        osc_energy_orig=osc_energy_orig,
        osc_energy_smooth=osc_energy_smooth,
        osc_reduction=osc_reduction,
        score=score,
    )


def select_window_binary_search(
    positions_orig: np.ndarray,
    sample_interval_s: float,
    window_min: int,
    window_max: int,
    max_tracking_err_rad: float,
    smooth_fn,
) -> tuple[int, SmoothingMetrics, list[SmoothingMetrics]]:
    """Pick the largest window in [min, max] whose max error stays within limit.

    Larger windows smooth more (lower oscillation energy) but increase
    deviation from the raw recording. Assuming max error grows monotonically
    with window size, binary search finds the most aggressive feasible filter.

    Returns:
        (best_window, best_metrics, probe_history)
    """
    lo = max(1, int(window_min))
    hi = max(lo, int(window_max))
    best_window = lo
    best_metrics: SmoothingMetrics | None = None
    history: list[SmoothingMetrics] = []

    while lo <= hi:
        mid = (lo + hi) // 2
        pos_smooth, _, _ = smooth_fn(positions_orig, sample_interval_s, window=mid)
        metrics = compute_smoothing_metrics(
            positions_orig,
            pos_smooth,
            sample_interval_s,
            mid,
            max_tracking_err_rad=max_tracking_err_rad,
        )
        history.append(metrics)

        if metrics.max_abs_error <= max_tracking_err_rad:
            best_window = mid
            best_metrics = metrics
            lo = mid + 1
        else:
            hi = mid - 1

    if best_metrics is None:
        pos_smooth, _, _ = smooth_fn(positions_orig, sample_interval_s, window=best_window)
        best_metrics = compute_smoothing_metrics(
            positions_orig,
            pos_smooth,
            sample_interval_s,
            best_window,
            max_tracking_err_rad=max_tracking_err_rad,
        )
        if not any(m.window == best_window for m in history):
            history.append(best_metrics)

    history.sort(key=lambda m: m.window)
    return best_window, best_metrics, history
