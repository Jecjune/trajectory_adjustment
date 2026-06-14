#!/usr/bin/env python3
"""Trajectory adjustment pipeline.

Loads a recorded trajectory (cam1.json), applies forward kinematics to get
end-effector poses, translates them by a configurable offset, solves inverse
kinematics back to joint angles, and saves the result as JSON.

The output preserves every field from the input; ``positions_rad`` in each
processed sample is updated. Optionally ``joint_feedback`` can be kept in sync
(see ``config.SYNC_JOINT_FEEDBACK``).
"""

import copy
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import config
from kinematics import Kinematics
from math_utils import angle_norm


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _sync_joint_feedback(sample: dict, positions_rad: list[float]) -> None:
    """Keep joint_feedback positions aligned with positions_rad."""
    feedback = sample.get("joint_feedback")
    if not feedback:
        return
    by_index = {item["joint_index"]: item for item in feedback}
    for joint_idx, angle in enumerate(positions_rad, start=1):
        if joint_idx in by_index:
            by_index[joint_idx]["position_rad"] = angle


def validate_joint_angles(samples: list) -> list[str]:
    """Check that all adjusted joint angles lie in [-π, π].

    Returns a list of error descriptions (empty list means pass).
    """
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
    """Check positions_rad matches joint_feedback for processed samples."""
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


def validate_joint_limits(
    kin: Kinematics,
    samples: list,
    max_errors: int = 10,
) -> tuple[int, list[str]]:
    """Count samples outside URDF joint limits and return sample errors."""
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


def validate_structure(original: dict, adjusted: dict) -> list[str]:
    """Check that the adjusted JSON has the same top-level keys as original,
    and that each sample retains the same keys (except positions_rad may differ).
    """
    errors = []

    # Top-level keys that may be added by the pipeline are allowed
    allowed_new_keys = {"stride", "translation_offset"}
    orig_keys = set(original.keys())
    adj_keys = set(adjusted.keys()) - allowed_new_keys
    missing = orig_keys - adj_keys
    if missing:
        errors.append(f"top-level keys missing in output: {sorted(missing)}")

    # Per-sample keys
    orig_samples = original.get("samples", [])
    adj_samples = adjusted.get("samples", [])
    if not orig_samples or not adj_samples:
        if not errors:
            errors.append("samples array empty in input or output")
        return errors

    orig_sample_keys = set(orig_samples[0].keys())
    adj_sample_keys = set(adj_samples[0].keys())
    missing_sample = orig_sample_keys - adj_sample_keys
    if missing_sample:
        errors.append(f"per-sample keys missing in output: {sorted(missing_sample)}")

    return errors


def verify_roundtrip(
    kin: Kinematics,
    adjusted_samples: list,
    original_positions: list[list[float]],
    selected_indices: list[int],
    offset: np.ndarray,
    tol_m: float,
    exclude_indices: set[int] | None = None,
) -> tuple[int, float]:
    """Verify FK → translate → IK → FK yields the expected pose.

    Args:
        exclude_indices: Frame indices to skip when counting failures (e.g.
                         approximate IK frames).

    Returns:
        (count_exceeding_tol, max_pos_err) among non-excluded frames.
    """
    exceeded = 0
    max_pos_err = 0.0
    exclude_indices = exclude_indices or set()

    for frame_idx, sample, q_orig_list in zip(
        selected_indices, adjusted_samples, original_positions,
    ):
        q_adj = np.array(sample["positions_rad"], dtype=np.float64)
        q_orig = np.array(q_orig_list, dtype=np.float64)

        pos_adj, _ = kin.forward_kinematics(q_adj)
        pos_orig, _ = kin.forward_kinematics(q_orig)

        pos_err = float(np.linalg.norm(pos_adj - (pos_orig + offset)))
        if frame_idx in exclude_indices:
            continue

        max_pos_err = max(max_pos_err, pos_err)
        if pos_err > tol_m:
            exceeded += 1

    return exceeded, max_pos_err


def summarize_approximate_errors(
    kin: Kinematics,
    output: dict,
    failed_indices: set[int],
    original: dict,
    offset: np.ndarray,
) -> tuple[int, float]:
    """Summarize position error for frames where IK did not converge.

    Returns:
        (approximate_count, max_position_error_m).
    """
    max_err = 0.0
    for idx in failed_indices:
        pos_err = _frame_position_error(kin, output, original, idx, offset)
        max_err = max(max_err, pos_err)
    return len(failed_indices), max_err


def _frame_position_error(
    kin: Kinematics,
    output: dict,
    original: dict,
    sample_index: int,
    offset: np.ndarray,
) -> float:
    """Return ‖FK(adjusted) − (FK(original) + offset)‖ for one sample."""
    q_adj = np.array(
        output["samples"][sample_index]["positions_rad"], dtype=np.float64,
    )
    q_orig = np.array(
        original["samples"][sample_index]["positions_rad"], dtype=np.float64,
    )
    pos_adj, _ = kin.forward_kinematics(q_adj)
    pos_orig, _ = kin.forward_kinematics(q_orig)
    return float(np.linalg.norm(pos_adj - (pos_orig + offset)))


def collect_approximate_ik_issues(
    kin: Kinematics,
    output: dict,
    original: dict,
    failed_indices: set[int],
    offset: np.ndarray,
    held_indices: set[int] | None = None,
) -> list[dict]:
    """Build issue records for frames that used an approximate IK solution."""
    held_indices = held_indices or set()
    issues = []
    for idx in sorted(failed_indices):
        sample = output["samples"][idx]
        orig_sample = original["samples"][idx]
        q_adj = np.array(sample["positions_rad"], dtype=np.float64)
        q_orig = np.array(orig_sample["positions_rad"], dtype=np.float64)
        pos_adj, _ = kin.forward_kinematics(q_adj)
        pos_orig, _ = kin.forward_kinematics(q_orig)
        pos_target = pos_orig + offset
        pos_err = float(np.linalg.norm(pos_adj - pos_target))
        issues.append({
            "sample_index": idx,
            "frame_index": sample.get("frame_index", idx),
            "reason": "ik_approximate",
            "positions_rad_original": q_orig.tolist(),
            "positions_rad_adjusted": q_adj.tolist(),
            "end_effector_position_original_m": pos_orig.tolist(),
            "end_effector_position_target_m": pos_target.tolist(),
            "end_effector_position_achieved_m": pos_adj.tolist(),
            "position_error_m": pos_err,
            "held_last_good": int(idx in held_indices),
        })
    return issues


def apply_hold_last_good_on_ik_failure(
    output: dict,
    selected_indices: list[int],
    failed_indices: set[int],
    *,
    sync_joint_feedback: bool,
) -> tuple[set[int], set[int]]:
    """Replace IK-failed frames with the last successfully solved joint angles.

    Walks frames in ``selected_indices`` order.  Failed frames copy
    ``last_good_q`` when available; otherwise the approximate IK result is kept.

    Returns:
        (held_indices, remaining_failed_indices)
    """
    held_indices: set[int] = set()
    remaining_failed: set[int] = set()
    last_good_q: list[float] | None = None

    for idx in selected_indices:
        if idx not in failed_indices:
            last_good_q = output["samples"][idx]["positions_rad"]
            continue

        if last_good_q is not None:
            sample = output["samples"][idx]
            sample["positions_rad"] = list(last_good_q)
            if sync_joint_feedback:
                _sync_joint_feedback(sample, last_good_q)
            held_indices.add(idx)
        else:
            remaining_failed.add(idx)

    return held_indices, remaining_failed


_ISSUES_CSV_HEADER = [
    "sample_index",
    "frame_index",
    "reason",
    "q0_orig", "q1_orig", "q2_orig", "q3_orig", "q4_orig", "q5_orig",
    "q0_adj", "q1_adj", "q2_adj", "q3_adj", "q4_adj", "q5_adj",
    "ee_orig_x_m", "ee_orig_y_m", "ee_orig_z_m",
    "ee_target_x_m", "ee_target_y_m", "ee_target_z_m",
    "ee_achieved_x_m", "ee_achieved_y_m", "ee_achieved_z_m",
    "position_error_m",
    "held_last_good",
]


def write_issues_output(path: str, *, issues: list[dict]) -> None:
    """Overwrite the issues CSV with approximate-IK sample details."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_ISSUES_CSV_HEADER)
        for issue in issues:
            q_orig = issue["positions_rad_original"]
            q_adj = issue["positions_rad_adjusted"]
            pos_orig = issue["end_effector_position_original_m"]
            pos_target = issue["end_effector_position_target_m"]
            pos_adj = issue["end_effector_position_achieved_m"]
            writer.writerow([
                issue["sample_index"],
                issue["frame_index"],
                issue["reason"],
                *q_orig,
                *q_adj,
                *pos_orig,
                *pos_target,
                *pos_adj,
                issue["position_error_m"],
                issue["held_last_good"],
            ])


def _count_limit_violation_samples(kin: Kinematics, samples: list) -> int:
    """Count samples with at least one joint outside URDF limits."""
    count = 0
    for sample in samples:
        q = np.array(sample["positions_rad"], dtype=np.float64)
        if np.any(q < kin.lower_limit - 1e-6) or np.any(q > kin.upper_limit + 1e-6):
            count += 1
    return count


def _print_run_summary(
    *,
    n: int,
    elapsed: float,
    ik_converged: int,
    held_count: int = 0,
    approx_count: int,
    approx_max_err_m: float,
    max_pe_m: float,
    exceeded: int,
    tol_mm: float,
    limit_joint_violations: int,
    limit_sample_violations: int,
    warnings: list[str],
    output_path: str | None = None,
    issues_output_path: str | None = None,
    issues_count: int = 0,
    success: bool,
    error_message: str | None = None,
) -> None:
    """Print a formatted end-of-run report."""
    width = 52
    sep = "─" * width

    def _pct(count: int, total: int) -> str:
        if total <= 0:
            return "0.0%"
        return f"{100.0 * count / total:.1f}%"

    def _line(label: str, value: str, indent: int = 2) -> None:
        pad = " " * indent
        if label:
            print(f"{pad}{label}: {value}")
        else:
            print(f"{pad}{value}")

    print()
    print(sep)
    print("  运行摘要")
    print(sep)
    _line("处理帧数", f"{n}  ({elapsed:.1f} s, {n / elapsed:.0f} frames/s)")

    print(f"  {sep}")
    print("  IK 求解")
    _line("已收敛", f"{ik_converged} / {n}  ({_pct(ik_converged, n)})")
    if held_count > 0:
        _line("沿用上一成功解", f"{held_count} / {n}  ({_pct(held_count, n)})")
    if approx_count > 0:
        _line("近似解", f"{approx_count} / {n}  ({_pct(approx_count, n)})")
        if config.ALLOW_IK_APPROXIMATE:
            _line("说明", "已启用 ALLOW_IK_APPROXIMATE，近似帧已写入输出", indent=4)
        if issues_output_path:
            _line(
                "近似解明细",
                f"已写入 {issues_output_path}（{issues_count} 条）",
                indent=4,
            )

    print(f"  {sep}")
    print("  末端位置误差")
    _line("含义", "‖FK(新关节角) − (FK(原关节角) + offset)‖")
    _line("阈值", f"{tol_mm:.0f} mm")
    if ik_converged > 0:
        print("    [已收敛帧]")
        _line("最大误差", f"{max_pe_m * 1000:.1f} mm", indent=4)
        status = "通过" if exceeded == 0 else "未通过"
        _line(
            "超阈值",
            f"{exceeded} / {ik_converged}  ({status})",
            indent=4,
        )
    if approx_count > 0:
        print("    [近似帧]")
        _line(
            "最大误差",
            f"{approx_max_err_m * 1000:.1f} mm（未参与阈值检查）",
            indent=4,
        )

    print(f"  {sep}")
    print("  URDF 关节限位（仅警告，不阻断输出）")
    _line("超限样本数", f"{limit_sample_violations} / {n}")
    _line("超限关节次数", f"{limit_joint_violations}")

    if warnings:
        print(f"  {sep}")
        print("  警告详情")
        for msg in warnings:
            if msg.startswith("..."):
                print(f"    {msg}")
            else:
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


def _process_batch(args: tuple) -> list[tuple[int, list[float], bool, int]]:
    """Process a batch of samples.  Each sample is handled independently.

    Args:
        args: (model_path, batch_indices, batch_samples, ik_kwargs,
               offset_array, dyn_cfg)

    Returns:
        List of (frame_idx, q_new, success, iters).
    """
    model_path, batch_indices, batch_samples, ik_kwargs, offset_arr, dyn_cfg = args
    offset = np.array(offset_arr, dtype=np.float64)
    end_pose = (
        np.array(dyn_cfg["end_pose"], dtype=np.float64)
        if dyn_cfg["end_pose"] is not None
        else None
    )

    kin = Kinematics(
        model_path,
        end_effector_name=dyn_cfg["end_effector_name"],
        end_pose=end_pose,
    )
    results = []

    for idx, sample in zip(batch_indices, batch_samples):
        q_orig = np.array(sample["positions_rad"], dtype=np.float64)

        # Forward kinematics
        pos, quat = kin.forward_kinematics(q_orig)
        target_pose = np.concatenate([pos + offset, quat])

        # IK – use original q as start for independence
        q_new, success, iters = kin.inverse_kinematics(
            target_pose, q_orig, eps=ik_kwargs["eps"],
        )

        q_normalized = angle_norm(q_new)
        results.append((idx, q_normalized.tolist(), success, iters))

    return results


def _collect_results(
    executor,
    batches,
    output,
    start_t,
    n,
    *,
    sync_joint_feedback: bool,
) -> set[int]:
    """Collect results from either parallel executor or sequential processing."""
    completed = 0
    failed_indices: set[int] = set()

    if executor is not None:
        batch_iter = executor.map(_process_batch, batches)
    else:
        batch_iter = (_process_batch(b) for b in batches)

    for batch_results in batch_iter:
        for idx, q_new_list, success, _iters in batch_results:
            if not success:
                failed_indices.add(idx)
            sample = output["samples"][idx]
            sample["positions_rad"] = q_new_list
            if sync_joint_feedback:
                _sync_joint_feedback(sample, q_new_list)
            completed += 1
            if completed % 2000 == 0 or completed == n:
                elapsed = time.perf_counter() - start_t
                print(f"  [{completed:5d}/{n}] processed  "
                      f"({elapsed:.1f} s, {completed/elapsed:.1f} frames/s)")

    return failed_indices


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    print(f"Model:     {config.MODEL_PATH}")
    print(f"Input:     {config.INPUT_JSON}")
    print(f"Output:    {config.OUTPUT_JSON}")
    print(f"Issues:    {config.ISSUES_OUTPUT}")
    print(f"Stride:    {config.STRIDE}")
    print(f"Offset:    ({config.TRANSLATION_DX}, {config.TRANSLATION_DY}, "
          f"{config.TRANSLATION_DZ})")
    print(f"Sync joint_feedback: {config.SYNC_JOINT_FEEDBACK}")
    print(f"Allow IK approximate: {config.ALLOW_IK_APPROXIMATE}")
    print(f"Hold last good on IK failure: {config.HOLD_LAST_GOOD_ON_IK_FAILURE}")
    print(f"End effector:  {config.END_EFFECTOR_NAME}")
    print(f"IK method:     analytic (ArcherY6)")
    print()

    if not Path(config.MODEL_PATH).is_file():
        print(f"ERROR: model file not found: {config.MODEL_PATH}")
        return 1
    if not Path(config.INPUT_JSON).is_file():
        print(f"ERROR: input JSON not found: {config.INPUT_JSON}")
        return 1

    # ---- Initialise kinematics -------------------------------------------
    print("Loading URDF model …")
    kin = Kinematics(
        config.MODEL_PATH,
        end_effector_name=config.END_EFFECTOR_NAME,
        end_pose=(
            np.array(config.END_POSE, dtype=np.float64)
            if config.END_POSE is not None
            else None
        ),
    )

    # ---- Load original & deep-copy for output ----------------------------
    print(f"Loading {config.INPUT_JSON} …")
    with open(config.INPUT_JSON, encoding="utf-8") as f:
        original = json.load(f)

    output = copy.deepcopy(original)
    total_samples = len(output["samples"])
    print(f"  samples in file: {total_samples}")
    print(f"  joint_count:     {output.get('joint_count')}")

    offset = np.array([config.TRANSLATION_DX,
                       config.TRANSLATION_DY,
                       config.TRANSLATION_DZ],
                      dtype=np.float64)

    # ---- Process samples (parallel) --------------------------------------
    start_t = time.perf_counter()
    selected_indices = list(range(0, total_samples, config.STRIDE))
    n = len(selected_indices)
    original_positions = [
        original["samples"][i]["positions_rad"] for i in selected_indices
    ]

    num_workers = config.NUM_WORKERS
    if num_workers <= 0:
        num_workers = os.cpu_count() or 4
    # Don't create more workers than frames
    num_workers = min(num_workers, n)
    print(f"  workers: {num_workers}")

    # Prepare IK kwargs (passed to each worker)
    ik_kwargs = {"eps": config.IK_EPS}
    dyn_cfg = {
        "end_effector_name": config.END_EFFECTOR_NAME,
        "end_pose": config.END_POSE,
    }

    # Split work into balanced batches
    batch_size = max(1, n // num_workers)
    batches = []
    for w in range(num_workers):
        w_start = w * batch_size
        w_end = n if w == num_workers - 1 else (w + 1) * batch_size
        if w_start >= w_end:
            break
        batch_indices = selected_indices[w_start:w_end]
        batch_samples = [output["samples"][i] for i in batch_indices]
        batches.append(
            (config.MODEL_PATH, batch_indices, batch_samples,
             ik_kwargs, offset.tolist(), dyn_cfg)
        )

    print(f"  batches: {len(batches)}  (max {batch_size} frames each)")

    # Process in parallel if available, otherwise fall back to sequential
    try:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            failed_indices = _collect_results(
                executor, batches, output, start_t, n,
                sync_joint_feedback=config.SYNC_JOINT_FEEDBACK,
            )
    except PermissionError:
        print("  (ProcessPool unavailable, falling back to sequential)")
        failed_indices = _collect_results(
            None, batches, output, start_t, n,
            sync_joint_feedback=config.SYNC_JOINT_FEEDBACK,
        )

    raw_failed_indices = failed_indices
    held_indices: set[int] = set()
    if config.HOLD_LAST_GOOD_ON_IK_FAILURE and raw_failed_indices:
        held_indices, failed_indices = apply_hold_last_good_on_ik_failure(
            output,
            selected_indices,
            raw_failed_indices,
            sync_joint_feedback=config.SYNC_JOINT_FEEDBACK,
        )

    ik_converged = n - len(raw_failed_indices)
    held_count = len(held_indices)
    ik_failures = len(failed_indices)
    elapsed = time.perf_counter() - start_t

    # ---- Stamp metadata ---------------------------------------------------
    output["stride"] = config.STRIDE
    output["translation_offset"] = {
        "dx": config.TRANSLATION_DX,
        "dy": config.TRANSLATION_DY,
        "dz": config.TRANSLATION_DZ,
    }

    approx_count = 0
    approx_max_err_m = 0.0
    if ik_failures > 0:
        approx_count, approx_max_err_m = summarize_approximate_errors(
            kin, output, failed_indices, original, offset,
        )

    approximate_issues = collect_approximate_ik_issues(
        kin, output, original, raw_failed_indices, offset, held_indices,
    )
    write_issues_output(config.ISSUES_OUTPUT, issues=approximate_issues)

    # ---- Validate ----------------------------------------------------------
    selected = [output["samples"][i] for i in selected_indices]

    angle_errors = validate_joint_angles(selected)
    feedback_errors = (
        validate_joint_feedback(selected)
        if config.SYNC_JOINT_FEEDBACK
        else []
    )
    struct_errors = validate_structure(original, output)
    limit_violations, limit_errors = validate_joint_limits(kin, selected)

    exclude_from_roundtrip: set[int] | None = set()
    if config.ALLOW_IK_APPROXIMATE:
        exclude_from_roundtrip |= failed_indices
    if config.HOLD_LAST_GOOD_ON_IK_FAILURE:
        exclude_from_roundtrip |= held_indices
    if not exclude_from_roundtrip:
        exclude_from_roundtrip = None
    exceeded, max_pe = verify_roundtrip(
        kin,
        selected,
        original_positions,
        selected_indices,
        offset,
        config.ROUNDTRIP_POS_TOL_M,
        exclude_indices=exclude_from_roundtrip,
    )

    limit_sample_violations = _count_limit_violation_samples(kin, selected)
    tol_mm = config.ROUNDTRIP_POS_TOL_M * 1000

    validation_errors = angle_errors + feedback_errors + struct_errors
    warning_messages = limit_errors.copy()
    if validation_errors:
        warning_messages = validation_errors + warning_messages

    error_message = None
    if angle_errors or feedback_errors or struct_errors:
        error_message = "结构或关节角验证未通过"
    elif ik_failures > 0 and not config.ALLOW_IK_APPROXIMATE:
        error_message = f"IK 未收敛 {ik_failures} 帧（ALLOW_IK_APPROXIMATE=False）"
    elif exceeded > 0:
        error_message = (
            f"已收敛帧中有 {exceeded} 帧末端误差超过 {tol_mm:.0f} mm"
        )

    if error_message:
        _print_run_summary(
            n=n,
            elapsed=elapsed,
            ik_converged=ik_converged,
            held_count=held_count,
            approx_count=approx_count,
            approx_max_err_m=approx_max_err_m,
            max_pe_m=max_pe,
            exceeded=exceeded,
            tol_mm=tol_mm,
            limit_joint_violations=limit_violations,
            limit_sample_violations=limit_sample_violations,
            warnings=warning_messages,
            issues_output_path=config.ISSUES_OUTPUT,
            issues_count=len(approximate_issues),
            success=False,
            error_message=error_message,
        )
        return 1

    # ---- Write output ----------------------------------------------------
    with open(config.OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    _print_run_summary(
        n=n,
        elapsed=elapsed,
        ik_converged=ik_converged,
        held_count=held_count,
        approx_count=approx_count,
        approx_max_err_m=approx_max_err_m,
        max_pe_m=max_pe,
        exceeded=exceeded,
        tol_mm=tol_mm,
        limit_joint_violations=limit_violations,
        limit_sample_violations=limit_sample_violations,
        warnings=warning_messages,
        output_path=config.OUTPUT_JSON,
        issues_output_path=config.ISSUES_OUTPUT,
        issues_count=len(approximate_issues),
        success=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
