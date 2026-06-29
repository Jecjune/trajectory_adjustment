#!/usr/bin/env python3
"""Plot joint position curves from trajectory JSON files.

Draws per-joint position vs time.  Supports:
  - single input (one curve per joint)
  - compare mode (--compare-opt overlays a second optimized trajectory)
  - waypoint markers and time-window zoom

Usage
-----
    cd trajectory_adjustment

    # Plot a single trajectory (all 6 joints)
    .venv/bin/python analysis/plot_trajectory.py \
        -i trajectory/xxx.json -o plot.png

    # Zoom into joint 5, time 100–105 s
    .venv/bin/python analysis/plot_trajectory.py \
        -i trajectory/xxx.json -j 5 --xlim 100 105 -o zoom.png

    # Overlay an optimized version
    .venv/bin/python analysis/plot_trajectory.py \
        -i trajectory/xxx.json --compare-opt trajectory_adj/xxx.json -o cmp.png
"""

from __future__ import annotations

import argparse
import json
import os as _os
import sys
from pathlib import Path

_os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Plot joint position curves from trajectory JSON",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("-i", "--input", required=True,
                   help="Input trajectory JSON (original or raw)")
    p.add_argument("-o", "--output", default=None,
                   help="Save figure to file (png/pdf/svg)")
    p.add_argument("--compare-opt", default=None,
                   help="Overlay a second trajectory JSON "
                        "(e.g. trajectory_adj/xxx.json)")
    p.add_argument("-j", "--joint", type=int, default=None,
                   help="Plot only this joint (0–5).  Omit to plot all 6.")
    p.add_argument("--xlim", nargs=2, type=float, default=None, metavar=("T0", "T1"),
                   help="Time range in seconds, e.g. --xlim 100 105")
    p.add_argument("-w", "--waypoint-stride", type=int, default=50,
                   help="Stride for waypoint markers [default: 50]")
    p.add_argument("--dt", type=float, default=0.01,
                   help="Sample interval in seconds [default: 0.01]")
    p.add_argument("--dpi", type=int, default=150,
                   help="Output DPI [default: 150]")
    p.add_argument("--figsize", nargs=2, type=float, default=None, metavar=("W", "H"),
                   help="Figure size in inches, e.g. 20 12")
    return p


def load_positions(path: str) -> np.ndarray:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return np.array(
        [s["positions_rad"] for s in data["samples"]], dtype=np.float64,
    )


def run(args: argparse.Namespace) -> int:
    if not HAS_MPL:
        print("ERROR: matplotlib is required.  pip install matplotlib")
        return 1
    if not Path(args.input).is_file():
        print(f"ERROR: input not found: {args.input}")
        return 1

    pos1 = load_positions(args.input)
    n, dof = pos1.shape
    t = np.arange(n) * args.dt

    pos2 = None
    label2 = ""
    if args.compare_opt:
        if not Path(args.compare_opt).is_file():
            print(f"ERROR: compare-opt not found: {args.compare_opt}")
            return 1
        pos2 = load_positions(args.compare_opt)
        if pos2.shape != pos1.shape:
            print("ERROR: shape mismatch between input and compare-opt")
            return 1
        label2 = Path(args.compare_opt).stem

    joints = [args.joint] if args.joint is not None else list(range(dof))
    n_joints = len(joints)

    # waypoint markers (on the first trajectory)
    wp_idx = list(range(0, n, args.waypoint_stride))
    if wp_idx[-1] != n - 1:
        wp_idx.append(n - 1)
    wp_t = t[wp_idx]

    t0, t1 = args.xlim if args.xlim else (t[0], t[-1])
    mask = (t >= t0) & (t <= t1)

    # ── figure ──────────────────────────────────────────────
    fig_w, fig_h = args.figsize if args.figsize else (16, 3 * n_joints)
    fig, axes = plt.subplots(
        n_joints, 1,
        figsize=(fig_w, fig_h),
        squeeze=False,
    )
    fig.suptitle(
        f"Joint Positions — {Path(args.input).name}",
        fontsize=13, fontweight="bold", y=0.99,
    )

    for row, j in enumerate(joints):
        ax = axes[row, 0]
        ax.plot(t[mask], pos1[mask, j], color="steelblue", linewidth=0.8,
                label="input")
        if pos2 is not None:
            ax.plot(t[mask], pos2[mask, j], color="darkorange", linewidth=1.0,
                    label=label2)

        # waypoint markers
        wp_vmask = (wp_t >= t0) & (wp_t <= t1)
        ax.scatter(
            wp_t[wp_vmask], pos1[wp_idx, j][wp_vmask],
            c="red", s=8, zorder=5, marker="o", label="waypoints",
        )

        ax.set_ylabel(f"Joint {j} (rad)")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(t0, t1)
        ax.legend(loc="upper right", fontsize=7, markerscale=1.2)
        if row == n_joints - 1:
            ax.set_xlabel("Time (s)")

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if args.output:
        fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved to {args.output}")
    else:
        plt.show()

    plt.close(fig)
    return 0


def main() -> int:
    return run(build_parser().parse_args())


if __name__ == "__main__":
    sys.exit(main())
