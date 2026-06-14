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
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import config
from kinematics import Kinematics
from math_utils import angle_norm, part2trans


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
    offset: np.ndarray,
    tol_m: float,
) -> tuple[int, float]:
    """Verify FK → translate → IK → FK yields the expected pose.

    Returns:
        (count_exceeding_tol, max_pos_err).
    """
    exceeded = 0
    max_pos_err = 0.0

    for sample, q_orig_list in zip(adjusted_samples, original_positions):
        q_adj = np.array(sample["positions_rad"], dtype=np.float64)
        q_orig = np.array(q_orig_list, dtype=np.float64)

        pos_adj, _ = kin.forward_kinematics(q_adj)
        pos_orig, _ = kin.forward_kinematics(q_orig)

        pos_err = float(np.linalg.norm(pos_adj - (pos_orig + offset)))
        max_pos_err = max(max_pos_err, pos_err)
        if pos_err > tol_m:
            exceeded += 1

    return exceeded, max_pos_err


# ---------------------------------------------------------------------------
# Batch-worker for parallel processing
# ---------------------------------------------------------------------------

def _process_batch(args: tuple) -> list[tuple[int, list[float], bool, int]]:
    """Process a batch of samples.  Each sample is handled independently.

    Args:
        args: (model_path, batch_indices, batch_samples, ik_kwargs, offset_array)

    Returns:
        List of (frame_idx, q_new, success, iters).
    """
    model_path, batch_indices, batch_samples, ik_kwargs, offset_arr = args
    offset = np.array(offset_arr, dtype=np.float64)

    kin = Kinematics(model_path)
    results = []

    for idx, sample in zip(batch_indices, batch_samples):
        q_orig = np.array(sample["positions_rad"], dtype=np.float64)

        # Forward kinematics
        pos, quat = kin.forward_kinematics(q_orig)
        target_pose = part2trans(pos + offset, quat)

        # IK – use original q as start for independence
        q_new, success, iters = kin.inverse_kinematics(
            target_pose, q_orig, **ik_kwargs,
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
) -> int:
    """Collect results from either parallel executor or sequential processing."""
    completed = 0
    ik_failures = 0

    if executor is not None:
        batch_iter = executor.map(_process_batch, batches)
    else:
        batch_iter = (_process_batch(b) for b in batches)

    for batch_results in batch_iter:
        for idx, q_new_list, success, _iters in batch_results:
            if not success:
                ik_failures += 1
            sample = output["samples"][idx]
            sample["positions_rad"] = q_new_list
            if sync_joint_feedback:
                _sync_joint_feedback(sample, q_new_list)
            completed += 1
            if completed % 2000 == 0 or completed == n:
                elapsed = time.perf_counter() - start_t
                print(f"  [{completed:5d}/{n}] processed  "
                      f"({elapsed:.1f} s, {completed/elapsed:.1f} frames/s)")

    return ik_failures


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    print(f"Model:     {config.MODEL_PATH}")
    print(f"Input:     {config.INPUT_JSON}")
    print(f"Output:    {config.OUTPUT_JSON}")
    print(f"Stride:    {config.STRIDE}")
    print(f"Offset:    ({config.TRANSLATION_DX}, {config.TRANSLATION_DY}, "
          f"{config.TRANSLATION_DZ})")
    print(f"Sync joint_feedback: {config.SYNC_JOINT_FEEDBACK}")
    print()

    if not Path(config.MODEL_PATH).is_file():
        print(f"ERROR: model file not found: {config.MODEL_PATH}")
        return 1
    if not Path(config.INPUT_JSON).is_file():
        print(f"ERROR: input JSON not found: {config.INPUT_JSON}")
        return 1

    # ---- Initialise kinematics -------------------------------------------
    print("Loading URDF model …")
    kin = Kinematics(config.MODEL_PATH)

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
    ik_kwargs = {
        "dt": config.IK_DT,
        "pinv_dt": config.IK_PINV_DT,
        "exit_eps": config.IK_EXIT_EPS,
        "feasible_eps": config.IK_FEASIBLE_EPS,
        "damp": config.IK_DAMP,
        "max_iter": config.IK_MAX_ITER,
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
             ik_kwargs, offset.tolist())
        )

    print(f"  batches: {len(batches)}  (max {batch_size} frames each)")

    # Process in parallel if available, otherwise fall back to sequential
    try:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            ik_failures = _collect_results(
                executor, batches, output, start_t, n,
                sync_joint_feedback=config.SYNC_JOINT_FEEDBACK,
            )
    except PermissionError:
        print("  (ProcessPool unavailable, falling back to sequential)")
        ik_failures = _collect_results(
            None, batches, output, start_t, n,
            sync_joint_feedback=config.SYNC_JOINT_FEEDBACK,
        )

    elapsed = time.perf_counter() - start_t
    print(f"\nDone – {n} frames in {elapsed:.1f} s "
          f"({n/elapsed:.1f} frames/s)")
    print(f"IK failures: {ik_failures}/{n}")

    # ---- Stamp metadata ---------------------------------------------------
    output["stride"] = config.STRIDE
    output["translation_offset"] = {
        "dx": config.TRANSLATION_DX,
        "dy": config.TRANSLATION_DY,
        "dz": config.TRANSLATION_DZ,
    }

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
    exceeded, max_pe = verify_roundtrip(
        kin, selected, original_positions, offset, config.ROUNDTRIP_POS_TOL_M,
    )

    print(f"Max position error: {max_pe*1000:.1f} mm")
    print(
        f"Frames exceeding {config.ROUNDTRIP_POS_TOL_M*1000:.0f} mm: "
        f"{exceeded}/{n}"
    )
    print(f"URDF joint-limit violations: {limit_violations}/{n}")

    validation_errors = angle_errors + feedback_errors + struct_errors + limit_errors
    if validation_errors:
        print("WARNING:", "; ".join(validation_errors[:10]))
        if len(validation_errors) > 10:
            print(f"WARNING: ... and {len(validation_errors) - 10} more")

    if angle_errors or feedback_errors or struct_errors:
        return 1
    if ik_failures > 0:
        print(f"ERROR: inverse kinematics failed on {ik_failures} frame(s)")
        return 1
    if exceeded > 0:
        print(
            "ERROR: round-trip position error exceeded "
            f"{config.ROUNDTRIP_POS_TOL_M*1000:.0f} mm on {exceeded} frame(s)"
        )
        return 1

    # ---- Write output ----------------------------------------------------
    with open(config.OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Wrote {config.OUTPUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
