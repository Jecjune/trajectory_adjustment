#!/usr/bin/env python3
# ============================================================================
# 轨迹平滑处理脚本 — Trajectory Smoothing Script
# ============================================================================
#
# 功能概述 / Overview:
#   对机器人关节轨迹的采样数据进行滑动窗口加权移动平均平滑处理，并自动
#   搜索最优滤波窗口大小。输出平滑后的轨迹 JSON 文件，同时保留原始数据中
#   的所有其他字段。
#
#   Applies a sliding-window weighted moving average to robot joint trajectory
#   samples, automatically searches for the optimal filter window size via
#   binary search, and writes the smoothed trajectory to JSON while preserving
#   all other fields from the original file.
#
# 依赖 / Dependencies:
#   - Python >= 3.8
#   - numpy  (pip install numpy)
#   - 无需其他第三方库 / No other third-party libraries required
#
# 使用方法 / Usage:
#   1. 修改同目录下的 config.py，设置输入/输出文件路径和参数
#      Edit config.py in the same directory to set input/output paths and parameters.
#
#   2. 运行脚本 / Run the script:
#        python trajectory_smoothing.py
#
#   配置文件说明 / config.py parameters:
#     JSON_NAME              : 轨迹文件名 / trajectory filename
#     INPUT_JSON             : 输入轨迹 JSON 路径 / input trajectory JSON path
#     OUTPUT_JSON            : 输出轨迹 JSON 路径 / output trajectory JSON path
#     STRIDE                 : 采样步长 (1 = 全部帧) / sampling stride (1 = all frames)
#     SAMPLE_INTERVAL_S      : 采样间隔 (秒), None 则自动读取
#     FILTER_WINDOW_MIN/MAX  : 滤波窗口搜索范围 (帧数)
#     V_MAX_RAD_S            : 角速度上限 (rad/s), 仅用于校验
#     A_MAX_RAD_S2           : 角加速度上限 (rad/s²), 仅用于校验
#     JOINT_LOWER_LIMIT_RAD  : 关节角下限 (rad), None 则跳过校验
#     JOINT_UPPER_LIMIT_RAD  : 关节角上限 (rad), None 则跳过校验
#     UPDATE_VELOCITIES       : 是否更新速度字段
#     SYNC_JOINT_FEEDBACK     : 是否同步 joint_feedback
#     MAX_TRACKING_ERR_RAD    : 最大允许跟踪误差 (rad)
#     MAX_VEL_VIOLATION_RAD_S : 速度超限容忍度 (rad/s)
#     MAX_ACCEL_VIOLATION_RAD_S2: 加速度超限容忍度 (rad/s²)
#
# 输出 / Output:
#   平滑后的 JSON 文件写入 OUTPUT_JSON 路径，并在终端打印运行摘要、
#   二分搜索探针指标表格和验证结果。
#
#   Smoothed JSON is written to OUTPUT_JSON; a run summary, binary search
#   probe metrics table, and validation results are printed to the terminal.
#
# 算法 / Algorithm:
#   - 加权移动平均: 使用 Bartlett (三角) 核，越靠近中心的样本权重越大
#   - 二分搜索: 在 [FILTER_WINDOW_MIN, FILTER_WINDOW_MAX] 范围内搜索
#     满足 MAX_TRACKING_ERR_RAD 约束的最大窗口
#   - 评分函数: 综合振荡能量 + 跟踪误差惩罚
#
# 作者 / Author:
#   hexfellow
#
# 日期 / Date:    2026-06
# ============================================================================

from __future__ import annotations

import copy
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---- 配置文件 (同目录) / Configuration file (same directory) ----
import config  # noqa: E402

# 脚本所在目录，所有 config 中的相对路径均以此为基准解析
SCRIPT_DIR = Path(__file__).resolve().parent


def _resolve_config_path(cfg_value: str) -> str:
    """Resolve a config path relative to the script directory."""
    return str(SCRIPT_DIR / cfg_value)

# ============================================================================
#  数学工具 / Math Utilities
# ============================================================================


def angle_norm(q: np.ndarray) -> np.ndarray:
    """Normalize joint angles to [-pi, pi]."""
    return (q + np.pi) % (2 * np.pi) - np.pi


# ============================================================================
#  滑动窗口加权移动平均 / Sliding-Window Weighted Moving Average
# ============================================================================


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


# ============================================================================
#  平滑度评估指标 / Smoothing Evaluation Metrics
# ============================================================================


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


# ============================================================================
#  验证函数 / Validation Functions
# ============================================================================


def _sync_joint_feedback(sample: dict, positions_rad: list[float]) -> None:
    """Sync joint_feedback positions_rad to match the smoothed values."""
    feedback = sample.get("joint_feedback")
    if not feedback:
        return
    by_index = {item["joint_index"]: item for item in feedback}
    for joint_idx, angle in enumerate(positions_rad, start=1):
        if joint_idx in by_index:
            by_index[joint_idx]["position_rad"] = angle


def validate_joint_angles(samples: list) -> list[str]:
    """Check that all joint angles are within [-π, π]."""
    errors = []
    for i, s in enumerate(samples):
        q = s.get("positions_rad")
        if q is None:
            errors.append(f"sample[{i}] missing positions_rad")
            continue
        for j, angle in enumerate(q):
            if angle < -np.pi - 1e-9 or angle > np.pi + 1e-9:
                errors.append(
                    f"sample[{i}] joint[{j}] = {angle:.4f} rad "
                    f"({np.degrees(angle):.1f}°) out of [-π, π]"
                )
    return errors


def validate_joint_feedback(samples: list) -> list[str]:
    """Check that positions_rad matches joint_feedback for every sample."""
    errors = []
    for i, sample in enumerate(samples):
        feedback = sample.get("joint_feedback")
        if not feedback:
            continue
        ordered = [
            item["position_rad"]
            for item in sorted(feedback, key=lambda item: item["joint_index"])
        ]
        if ordered != sample["positions_rad"]:
            errors.append(f"sample[{i}] positions_rad != joint_feedback")
    return errors


def validate_structure(original: dict, optimized: dict) -> list[str]:
    """Check that the output JSON preserves all top-level and per-sample keys."""
    errors = []
    allowed_new_keys: set[str] = set()
    orig_keys = set(original.keys())
    opt_keys = set(optimized.keys()) - allowed_new_keys
    missing = orig_keys - opt_keys
    if missing:
        errors.append(f"top-level keys missing in output: {sorted(missing)}")

    orig_samples = original.get("samples", [])
    opt_samples = optimized.get("samples", [])
    if not orig_samples or not opt_samples:
        if not errors:
            errors.append("samples array empty in input or output")
        return errors

    orig_sample_keys = set(orig_samples[0].keys())
    opt_sample_keys = set(opt_samples[0].keys())
    missing_sample = orig_sample_keys - opt_sample_keys
    if missing_sample:
        errors.append(f"per-sample keys missing in output: {sorted(missing_sample)}")
    return errors


def validate_joint_limits(
    samples: list,
    lower_limit: np.ndarray,
    upper_limit: np.ndarray,
    max_errors: int = 10,
) -> tuple[int, list[str]]:
    """Check joint angles against configured joint limits."""
    errors = []
    violations = 0
    for i, sample in enumerate(samples):
        q = np.array(sample["positions_rad"], dtype=np.float64)
        for j, angle in enumerate(q):
            if j >= len(lower_limit) or j >= len(upper_limit):
                continue
            if angle < lower_limit[j] - 1e-6 or angle > upper_limit[j] + 1e-6:
                violations += 1
                if len(errors) < max_errors:
                    errors.append(
                        f"sample[{i}] joint[{j}] = {angle:.4f} rad outside "
                        f"[{lower_limit[j]:.2f}, {upper_limit[j]:.2f}]"
                    )
    if violations > len(errors):
        errors.append(f"... and {violations - len(errors)} more limit violations")
    return violations, errors


def validate_tracking_error(
    original_positions: np.ndarray,
    optimized_positions: np.ndarray,
    max_err_rad: float,
) -> tuple[int, float, list[str]]:
    """Check how much the smoothed trajectory deviates from the original."""
    diff = np.abs(optimized_positions - original_positions)
    max_per_frame = np.max(diff, axis=1)
    max_err = float(np.max(diff))
    exceeded = int(np.sum(max_per_frame > max_err_rad))
    errors = []
    if exceeded > 0:
        errors.append(
            f"{exceeded} frames exceed tracking error {max_err_rad:.3f} rad "
            f"(max {max_err:.4f} rad)"
        )
    return exceeded, max_err, errors


def validate_kinematic_limits(
    velocities: np.ndarray,
    accelerations: np.ndarray,
    v_max: float,
    a_max: float,
    max_vel_tol: float,
    max_accel_tol: float,
) -> tuple[int, int, list[str]]:
    """Check velocity and acceleration against configured limits."""
    v_excess = np.maximum(0.0, np.abs(velocities) - v_max)
    a_excess = np.maximum(0.0, np.abs(accelerations) - a_max)
    vel_violations = int(np.sum(v_excess > max_vel_tol))
    accel_violations = int(np.sum(a_excess > max_accel_tol))
    errors = []
    if vel_violations > 0:
        errors.append(
            f"{vel_violations} velocity samples exceed {v_max} rad/s "
            f"(tolerance {max_vel_tol})"
        )
    if accel_violations > 0:
        errors.append(
            f"{accel_violations} acceleration samples exceed {a_max} rad/s² "
            f"(tolerance {max_accel_tol})"
        )
    return vel_violations, accel_violations, errors


# ============================================================================
#  输出格式化 / Output Formatting
# ============================================================================


def _print_metrics_table(history: list[SmoothingMetrics], best_window: int) -> None:
    """Print the binary search probe metrics table."""
    if not history:
        return

    print()
    print("  二分搜索探针指标")
    print("  " + "─" * 86)
    header = (
        f"  {'window':>6}  {'mean_err':>9}  {'max_err':>9}  {'var_res':>9}  "
        f"{'osc_orig':>9}  {'osc_smooth':>10}  {'osc_ratio':>9}  {'score':>9}"
    )
    print(header)
    print("  " + "─" * 86)
    for m in history:
        marker = " ←" if m.window == best_window else ""
        print(
            f"  {m.window:6d}  {m.mean_abs_error:9.4f}  {m.max_abs_error:9.4f}  "
            f"{m.residual_variance:9.2e}  {m.osc_energy_orig:9.2f}  "
            f"{m.osc_energy_smooth:10.2f}  {m.osc_reduction:9.3f}  {m.score:9.4f}{marker}"
        )
    print("  " + "─" * 86)
    print("  mean_err / max_err: 相对原始轨迹的平均/最大绝对偏差 (rad)")
    print("  var_res:           残差 (smooth−orig) 的关节方差均值")
    print("  osc_orig/smooth:   二阶差分 RMS 振荡能量 (rad/s²)")
    print("  osc_ratio:         平滑后 / 原始 振荡能量比 (越小越平滑)")
    print()


def _print_run_summary(
    *,
    n: int,
    filter_window: int,
    metrics: SmoothingMetrics,
    elapsed: float,
    max_track_err_rad: float,
    track_exceeded: int,
    vel_violations: int,
    accel_violations: int,
    limit_joint_violations: int,
    limit_sample_violations: int,
    warnings: list[str],
    output_path: str | None = None,
    success: bool,
    error_message: str | None = None,
) -> None:
    """Print the final run summary with all metrics and validation results."""
    width = 52
    sep = "─" * width

    print()
    print(sep)
    print("  轨迹平滑运行摘要")
    print(sep)
    print(f"  处理帧数:     {n}  ({elapsed:.2f} s, {n / elapsed:.0f} frames/s)")
    print(f"  最优滤波窗口: {filter_window} 帧 (搜索范围 "
          f"[{config.FILTER_WINDOW_MIN}, {config.FILTER_WINDOW_MAX}])")
    print(f"  {sep}")
    print("  量化指标 (最优窗口)")
    print(f"    平均绝对偏差:   {metrics.mean_abs_error:.4f} rad")
    print(f"    最大绝对偏差:   {metrics.max_abs_error:.4f} rad "
          f"({np.degrees(metrics.max_abs_error):.2f}°)")
    print(f"    残差方差:       {metrics.residual_variance:.4e}")
    print(f"    原始振荡能量:   {metrics.osc_energy_orig:.2f} rad/s²")
    print(f"    平滑振荡能量:   {metrics.osc_energy_smooth:.2f} rad/s²")
    print(f"    振荡能量比:     {metrics.osc_reduction:.3f}")
    print(f"    综合评分:       {metrics.score:.4f} (越低越好)")
    print(f"  {sep}")
    print("  相对原始轨迹 (验证)")
    print(f"    最大关节误差: {max_track_err_rad:.4f} rad "
          f"({np.degrees(max_track_err_rad):.2f}°)")
    print(f"    超阈值帧数:   {track_exceeded}")
    print(f"  {sep}")
    print("  运动学约束")
    print(f"    速度超限样本:   {vel_violations}")
    print(f"    加速度超限样本: {accel_violations}")
    print(f"  {sep}")
    print("  关节限位校验 (仅警告)")
    print(f"    超限样本数:   {limit_sample_violations} / {n}")
    print(f"    超限关节次数: {limit_joint_violations}")
    if warnings:
        print(f"  {sep}")
        print("  警告详情")
        for msg in warnings:
            print(f"    · {msg}")
    print(f"  {sep}")
    if success and output_path:
        print(f"  结果: 已写入 {output_path}")
    elif error_message:
        print(f"  结果: 失败 — {error_message}")
    else:
        print("  结果: 失败")
    print(sep)
    print()


# ============================================================================
#  主流程 / Main Pipeline
# ============================================================================


def _get_joint_limits() -> tuple[np.ndarray, np.ndarray] | None:
    """Read joint limits from config; return None if not configured."""
    lower = getattr(config, "JOINT_LOWER_LIMIT_RAD", None)
    upper = getattr(config, "JOINT_UPPER_LIMIT_RAD", None)
    if lower is None or upper is None:
        return None
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    if len(lower) != len(upper):
        print("WARNING: JOINT_LOWER_LIMIT_RAD and JOINT_UPPER_LIMIT_RAD "
              "lengths differ; skipping joint limit validation.")
        return None
    return lower, upper


def main() -> int:
    """Run the trajectory smoothing pipeline.

    Returns:
        0 on success, 1 on failure.
    """
    print(f"Input:             {config.INPUT_JSON}")
    print(f"Output:            {config.OUTPUT_JSON}")
    print(f"Stride:            {config.STRIDE}")
    print(f"Filter window:     [{config.FILTER_WINDOW_MIN}, {config.FILTER_WINDOW_MAX}]")
    print(f"Update velocities: {config.UPDATE_VELOCITIES}")
    print(f"Sync joint_feedback: {config.SYNC_JOINT_FEEDBACK}")
    print()

    input_path = _resolve_config_path(config.INPUT_JSON)
    output_path = _resolve_config_path(config.OUTPUT_JSON)

    if not Path(input_path).is_file():
        print(f"ERROR: input JSON not found: {input_path} (config: {config.INPUT_JSON})")
        return 1

    joint_limits = _get_joint_limits()
    if joint_limits is None:
        print("Joint limit validation: disabled (JOINT_LOWER/UPPER_LIMIT_RAD not set)")

    print(f"Loading {input_path} …")
    with open(input_path, encoding="utf-8") as f:
        original = json.load(f)

    output = copy.deepcopy(original)
    total_samples = len(output["samples"])
    print(f"  samples in file: {total_samples}")
    print(f"  joint_count:     {output.get('joint_count')}")

    sample_interval_s = config.SAMPLE_INTERVAL_S
    if sample_interval_s is None:
        sample_interval_s = float(original.get("sample_interval_s", 0.01))
    print(f"  sample_interval: {sample_interval_s} s")

    selected_indices = list(range(0, total_samples, config.STRIDE))
    n = len(selected_indices)

    positions_orig = np.array(
        [original["samples"][i]["positions_rad"] for i in selected_indices],
        dtype=np.float64,
    )

    start_t = time.perf_counter()
    print(
        f"Searching optimal filter window in "
        f"[{config.FILTER_WINDOW_MIN}, {config.FILTER_WINDOW_MAX}] …"
    )
    best_window, best_metrics, probe_history = select_window_binary_search(
        positions_orig,
        sample_interval_s,
        config.FILTER_WINDOW_MIN,
        config.FILTER_WINDOW_MAX,
        config.MAX_TRACKING_ERR_RAD,
        smooth_trajectory,
    )
    _print_metrics_table(probe_history, best_window)
    print(f"Selected window: {best_window}")

    pos_smooth, vel_smooth, acc_smooth = smooth_trajectory(
        positions_orig,
        sample_interval_s,
        window=best_window,
    )
    elapsed = time.perf_counter() - start_t

    # Write smoothed angles back into the output structure
    for local_i, frame_idx in enumerate(selected_indices):
        q_new = angle_norm(pos_smooth[local_i]).tolist()
        sample = output["samples"][frame_idx]
        sample["positions_rad"] = q_new
        if config.UPDATE_VELOCITIES and "velocities_rad_s" in sample:
            sample["velocities_rad_s"] = vel_smooth[local_i].tolist()
        if config.SYNC_JOINT_FEEDBACK:
            _sync_joint_feedback(sample, q_new)

    # ---- Validation ----
    selected = [output["samples"][i] for i in selected_indices]

    angle_errors = validate_joint_angles(selected)
    feedback_errors = (
        validate_joint_feedback(selected)
        if config.SYNC_JOINT_FEEDBACK
        else []
    )
    struct_errors = validate_structure(original, output)

    # Joint limit validation (only if limits are configured)
    limit_violations = 0
    limit_sample_violations = 0
    limit_errors: list[str] = []
    if joint_limits is not None:
        lower, upper = joint_limits
        limit_violations, limit_errors = validate_joint_limits(selected, lower, upper)
        limit_sample_violations = sum(
            1
            for s in selected
            if np.any(
                np.array(s["positions_rad"]) < lower - 1e-6
            )
            or np.any(np.array(s["positions_rad"]) > upper + 1e-6)
        )

    track_exceeded, max_track_err, track_errors = validate_tracking_error(
        positions_orig,
        pos_smooth,
        config.MAX_TRACKING_ERR_RAD,
    )
    vel_violations, accel_violations, kin_errors = validate_kinematic_limits(
        vel_smooth,
        acc_smooth,
        config.V_MAX_RAD_S,
        config.A_MAX_RAD_S2,
        config.MAX_VEL_VIOLATION_RAD_S,
        config.MAX_ACCEL_VIOLATION_RAD_S2,
    )

    validation_errors = angle_errors + feedback_errors + struct_errors + track_errors
    warning_messages = limit_errors.copy()
    if kin_errors:
        warning_messages = kin_errors + warning_messages
    if validation_errors:
        warning_messages = validation_errors + warning_messages

    error_message = None
    if angle_errors or feedback_errors or struct_errors:
        error_message = "结构或关节角验证未通过"
    elif track_errors:
        error_message = track_errors[0]

    if error_message:
        _print_run_summary(
            n=n,
            filter_window=best_window,
            metrics=best_metrics,
            elapsed=elapsed,
            max_track_err_rad=max_track_err,
            track_exceeded=track_exceeded,
            vel_violations=vel_violations,
            accel_violations=accel_violations,
            limit_joint_violations=limit_violations,
            limit_sample_violations=limit_sample_violations,
            warnings=warning_messages,
            success=False,
            error_message=error_message,
        )
        return 1

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    _print_run_summary(
        n=n,
        filter_window=best_window,
        metrics=best_metrics,
        elapsed=elapsed,
        max_track_err_rad=max_track_err,
        track_exceeded=track_exceeded,
        vel_violations=vel_violations,
        accel_violations=accel_violations,
        limit_joint_violations=limit_violations,
        limit_sample_violations=limit_sample_violations,
        warnings=warning_messages,
        output_path=output_path,
        success=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
