"""How accurate must odometry be for DBH? Perturb the ground-truth LiDAR trajectory with smooth errors of
controlled size, rebuild the map from the same recorded scans, and run the inventory on each map.

    python eval/pose_sensitivity.py --run experiments/results/m2/pilot --out experiments/results/m3/pose_sensitivity.json

Error model (independent sweeps, each zero at the start like odometry drift):
  position: 3D random walk, Gaussian-smoothed over --smooth-s, scaled to the target RMS (z at 30 %)
  yaw:      1D random walk about the vertical, same smoothing, scaled to the target RMS
Smoothness matters: white jitter would blur every scan, while odometry error is correlated in time and shows up
as misalignment between *passes* over the same stem.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "mapping"))

from build_map import MapJob, build_maps  # noqa: E402
from eval_map_inventory import evaluate  # noqa: E402

from forest_inventory import InventoryConfig  # noqa: E402
from forestgen import Forest  # noqa: E402


def smooth_walk(n: int, dims: int, sigma_samples: float, rng: np.random.Generator) -> np.ndarray:
    w = np.cumsum(rng.standard_normal((n, dims)), axis=0)
    w = gaussian_filter1d(w, sigma_samples, axis=0, mode="nearest")
    return w - w[0]


def perturb(T: np.ndarray, kind: str, level: float, smooth_s: float, seed: int) -> np.ndarray:
    """T: TUM rows (t x y z qx qy qz qw). level: position RMS [m] or yaw RMS [deg]."""
    out = T.copy()
    if level == 0:
        return out
    rng = np.random.default_rng(seed)
    rate = 1.0 / np.median(np.diff(T[:, 0]))
    if kind == "position":
        e = smooth_walk(len(T), 3, smooth_s * rate, rng) * np.array([1.0, 1.0, 0.3])
        e *= level / np.sqrt(np.mean(np.sum(e**2, axis=1)))
        out[:, 1:4] += e
    elif kind == "yaw":
        y = smooth_walk(len(T), 1, smooth_s * rate, rng)[:, 0]
        y *= np.deg2rad(level) / np.sqrt(np.mean(y**2))
        # rotate the trajectory about its start point (like accumulated heading drift)
        Rz = Rot.from_euler("z", y)
        p0 = T[0, 1:4]
        out[:, 1:4] = p0 + Rz.apply(T[:, 1:4] - p0)
        out[:, 4:8] = (Rz * Rot.from_quat(T[:, 4:8])).as_quat()
    else:
        raise ValueError(kind)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run dir with bag/, gt_lidar.tum, gt_body.tum, forest_*/")
    p.add_argument("--pos-cm", type=float, nargs="+", default=[0, 0.5, 1, 2, 5, 10, 20])
    p.add_argument("--yaw-deg", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    p.add_argument("--smooth-s", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)

    T = np.loadtxt(a.run / "gt_lidar.tum")
    forest = Forest.load(next(a.run.glob("forest_*")))
    traj_xy = np.loadtxt(a.run / "gt_body.tum")[:, 1:3]
    cases = [("position", v / 100.0) for v in a.pos_cm] + [("yaw", v) for v in a.yaw_deg]
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []
        for i, (kind, lvl) in enumerate(cases):
            f = Path(tmp) / f"traj_{i}.tum"
            np.savetxt(f, perturb(T, kind, lvl, a.smooth_s, a.seed + i), fmt="%.6f")
            jobs.append(MapJob(Path(tmp) / f"map_{i}.npy", f))
        build_maps(a.run / "bag", jobs)
        for i, (kind, lvl) in enumerate(cases):
            pts = np.load(Path(tmp) / f"map_{i}.npy")
            _, res = evaluate(pts, forest, traj_xy, 8.0, InventoryConfig())
            q = res["reachable"]
            row = {"kind": kind, "level": lvl, "unit": "m" if kind == "position" else "deg", "map_points": int(len(pts)),
                   "recall": q["recall"], "precision": q["precision"], "dbh_rmse_m": q.get("dbh_rmse_m"),
                   "dbh_bias_m": q.get("dbh_bias_m"), "pos_rmse_m": q.get("pos_rmse_m"), "n_gt": q["n_gt"]}  # fmt: skip
            results.append(row)
            lv = f"{lvl * 100:.1f} cm" if kind == "position" else f"{lvl:.2f} deg"
            dbh = "n/a" if row["dbh_rmse_m"] is None else f"{row['dbh_rmse_m'] * 100:.2f} cm"
            print(f"{kind:8s} {lv:>9s}: map {len(pts):>8d} pts | recall {q['recall']:.2f} precision {q['precision']:.2f} | DBH RMSE {dbh}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"run": str(a.run), "smooth_s": a.smooth_s, "results": results}, indent=2, default=float))


if __name__ == "__main__":
    main()
