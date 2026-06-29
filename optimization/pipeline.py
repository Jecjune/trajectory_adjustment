#!/usr/bin/env python3
"""Trajectory smoothing pipeline.

Loads a recorded trajectory JSON, applies a sliding-window weighted moving
average to joint positions, and writes the result back to JSON while
preserving all other fields.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

_proj_root = str(Path(__file__).resolve().parent.parent)
if _proj_root not in sys.path:
    sys.path.insert(0, _proj_root)

import numpy as np

from optimization import config
from optimization.metrics import SmoothingMetrics, select_window_binary_search
from optimization.moving_average import smooth_trajectory
from common.kinematics import Kinematics
from common.math_utils import angle_norm


def _sync_joint_feedback(sample: dict, positions_rad: list[float]) -> None:
    feedback = sample.get("joint_feedback")
    if not feedback:
        return
    by_index = {item["joint_index"]: item for item in feedback}
    for joint_idx, angle in enumerate(positions_rad, start=1):
        if joint_idx in by_index:
            by_index[joint_idx]["position_rad"] = angle


def validate_joint_angles(samples: list) -> list[str]:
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
    kin: Kinematics,
    samples: list,
    max_errors: int = 10,
) -> tuple[int, list[str]]:
    errors = []
    violations = 0
    for i, sample in enumerate(samples):
        q = np.array(sample["positions_rad"], dtype=np.float64)
        for j, angle in enumerate(q):
            if angle < kin.lower_limit[j] - 1e-6 or angle > kin.upper_limit[j] + 1e-6:
                violations += 1
                if len(errors) < max_errors:
                    errors.append(
                        f"sample[{i}] joint[{j}] = {angle:.4f} rad outside "
                        f"[{kin.lower_limit[j]:.2f}, {kin.upper_limit[j]:.2f}]"
                    )
    if violations > len(errors):
        errors.append(f"... and {violations - len(errors)} more limit violations")
    return violations, errors


def validate_tracking_error(
    original_positions: np.ndarray,
    optimized_positions: np.ndarray,
    max_err_rad: float,
) -> tuple[int, float, list[str]]:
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


def _print_metrics_table(history: list[SmoothingMetrics], best_window: int) -> None:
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
    print("  URDF 关节限位（仅警告）")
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


def main() -> int:
    print(f"Model:             {config.MODEL_PATH}")
    print(f"Input:             {config.INPUT_JSON}")
    print(f"Output:            {config.OUTPUT_JSON}")
    print(f"Stride:            {config.STRIDE}")
    print(f"Filter window:     [{config.FILTER_WINDOW_MIN}, {config.FILTER_WINDOW_MAX}]")
    print(f"Update velocities: {config.UPDATE_VELOCITIES}")
    print(f"Sync joint_feedback: {config.SYNC_JOINT_FEEDBACK}")
    print()

    if not Path(config.MODEL_PATH).is_file():
        print(f"ERROR: model file not found: {config.MODEL_PATH}")
        return 1
    if not Path(config.INPUT_JSON).is_file():
        print(f"ERROR: input JSON not found: {config.INPUT_JSON}")
        return 1

    print("Loading URDF model …")
    kin = Kinematics(config.MODEL_PATH)

    print(f"Loading {config.INPUT_JSON} …")
    with open(config.INPUT_JSON, encoding="utf-8") as f:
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

    for local_i, frame_idx in enumerate(selected_indices):
        q_new = angle_norm(pos_smooth[local_i]).tolist()
        sample = output["samples"][frame_idx]
        sample["positions_rad"] = q_new
        if config.UPDATE_VELOCITIES and "velocities_rad_s" in sample:
            sample["velocities_rad_s"] = vel_smooth[local_i].tolist()
        if config.SYNC_JOINT_FEEDBACK:
            _sync_joint_feedback(sample, q_new)

    selected = [output["samples"][i] for i in selected_indices]
    angle_errors = validate_joint_angles(selected)
    feedback_errors = (
        validate_joint_feedback(selected)
        if config.SYNC_JOINT_FEEDBACK
        else []
    )
    struct_errors = validate_structure(original, output)
    limit_violations, limit_errors = validate_joint_limits(kin, selected)
    limit_sample_violations = sum(
        1
        for s in selected
        if np.any(
            np.array(s["positions_rad"]) < kin.lower_limit - 1e-6
        )
        or np.any(np.array(s["positions_rad"]) > kin.upper_limit + 1e-6)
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

    with open(config.OUTPUT_JSON, "w", encoding="utf-8") as f:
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
        output_path=config.OUTPUT_JSON,
        success=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
