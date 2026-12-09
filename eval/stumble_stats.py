"""Stumbles in policy runs, from the ground-truth body pose (gt_body.tum).

    python eval/stumble_stats.py RUN_DIR [RUN_DIR ...]

Per run: the largest body tilt (angle between body z and world z), the seconds spent tilted more than 15 deg and
more than 25 deg, and the largest angular rate. The terrain slopes up to ~10 deg on these plots, so tilt above 15
deg is a stumble; on s3_d300 (gait policy, before path smoothing) one stumble onto a 21 cm log reached 28.9 deg
tilt (roll swinging over 39 deg) and cut FAST-LIO2 map recall to 0.73.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


def stats(run: Path) -> dict:
    g = np.loadtxt(run / "gt_body.tum")
    t, rot = g[:, 0], R.from_quat(g[:, 4:8])
    tilt = np.degrees(np.arccos(np.clip(rot.apply([0, 0, 1.0])[:, 2], -1, 1)))
    dt = np.diff(t)
    rate = np.degrees((rot[1:] * rot[:-1].inv()).magnitude()) / np.maximum(dt, 1e-6)
    step = np.median(dt)
    return {"max_tilt_deg": float(tilt.max()), "s_tilt_gt15": float((tilt > 15).sum() * step),
            "s_tilt_gt25": float((tilt > 25).sum() * step), "max_rate_dps": float(np.percentile(rate, 99.99))}  # fmt: skip


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    a = p.parse_args(argv)
    print("| run | max tilt | s tilted > 15° | s tilted > 25° | peak angular rate |\n| --- | --- | --- | --- | --- |")
    for run in a.runs:
        if not (run / "gt_body.tum").exists():
            continue
        s = stats(run)
        print(f"| {run.name} | {s['max_tilt_deg']:.1f}° | {s['s_tilt_gt15']:.1f} | {s['s_tilt_gt25']:.1f} | {s['max_rate_dps']:.0f} °/s |")


if __name__ == "__main__":
    main()
