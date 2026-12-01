"""Score an odometry trajectory against simulator ground truth with evo. Run in the project venv.

    python mapping/eval_odometry.py --gt gt_body.tum --est fastlio.tum --name fast_lio --out metrics.json
    python mapping/eval_odometry.py --gt gt_lidar.tum --est kiss.tum --name kiss_icp --try-offsets 0 0.05 0.1

Metrics (translation in metres, path length from ground truth):
  ate_rmse_m          absolute trajectory error after SE(3) Umeyama alignment (shape of the trajectory)
  rpe_10m_rmse_pct    relative translation error over 10 m segments, as % of 10 m
  end_drift_pct       final position error with only the start pose aligned, / path length
  end_yaw_err_deg     final heading error with only the start pose aligned
--try-offsets: candidate time offsets added to the estimate's stamps (e.g. scan start vs end); the one with
the lowest ATE is used and reported, so a pose-time convention mismatch is not scored as drift.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from evo.core import metrics, sync
from evo.tools import file_interface


def score(gt_path: Path, est_path: Path, offset: float = 0.0, max_diff: float = 0.006) -> dict:
    gt = file_interface.read_tum_trajectory_file(str(gt_path))
    est = file_interface.read_tum_trajectory_file(str(est_path))
    est.timestamps = est.timestamps + offset
    gt_s, est_s = sync.associate_trajectories(gt, est, max_diff=max_diff)
    n_est = est.num_poses

    est_se3 = copy.deepcopy(est_s)
    est_se3.align(gt_s, correct_scale=False)
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((gt_s, est_se3))

    rpe = metrics.RPE(metrics.PoseRelation.translation_part, delta=10.0, delta_unit=metrics.Unit.meters, all_pairs=True)
    rpe.process_data((gt_s, est_s))

    est_org = copy.deepcopy(est_s)
    est_org.align_origin(gt_s)
    end_err = float(np.linalg.norm(est_org.positions_xyz[-1] - gt_s.positions_xyz[-1]))
    R_end = gt_s.poses_se3[-1][:3, :3].T @ est_org.poses_se3[-1][:3, :3]
    yaw_err = float(np.degrees(np.arctan2(R_end[1, 0], R_end[0, 0])))
    length = float(gt_s.path_length)
    return {
        "time_offset_s": offset,
        "poses_matched": int(gt_s.num_poses),
        "poses_estimated": int(n_est),
        "duration_s": float(gt_s.timestamps[-1] - gt_s.timestamps[0]),
        "path_length_m": length,
        "ate_rmse_m": float(ape.get_statistic(metrics.StatisticsType.rmse)),
        "ate_max_m": float(ape.get_statistic(metrics.StatisticsType.max)),
        "rpe_10m_rmse_pct": float(rpe.get_statistic(metrics.StatisticsType.rmse)) / 10.0 * 100.0,
        "end_err_m": end_err,
        "end_drift_pct": 100.0 * end_err / length,
        "end_yaw_err_deg": yaw_err,
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", type=Path, required=True)
    p.add_argument("--est", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--try-offsets", type=float, nargs="+", default=[0.0])
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    results = [score(a.gt, a.est, off) for off in a.try_offsets]
    best = min(results, key=lambda r: r["ate_rmse_m"])
    best["method"] = a.name
    if len(results) > 1:
        best["offsets_tried"] = {f"{r['time_offset_s']:+.3f}": round(r["ate_rmse_m"], 4) for r in results}
    print(
        f"{a.name:9s} ATE {best['ate_rmse_m']:.3f} m | RPE@10m {best['rpe_10m_rmse_pct']:.2f} % | "
        f"end drift {best['end_err_m']:.2f} m = {best['end_drift_pct']:.2f} % of {best['path_length_m']:.0f} m | "
        f"end yaw {best['end_yaw_err_deg']:+.2f} deg | matched {best['poses_matched']}/{best['poses_estimated']}"
    )
    if a.out:
        a.out.write_text(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
