"""Which part of the odometry error costs inventory? Rebuild the map from ground-truth LiDAR poses with one
component of the estimate's actual error swapped in at a time, and run the inventory on each.

    python eval/error_decomposition.py --run experiments/results/m2/s1_d800_policy --bag BAG \
        --out experiments/results/m3/error_decomposition_s1_d800_policy.json

Components (the estimate is placed in the world with the start pose only, as for its map):
  full   the estimate itself (should reproduce map_<source> scores)
  z      ground-truth pose, estimate's height
  xy     ground-truth pose, estimate's horizontal position
  yaw    ground-truth pose, estimate's heading error applied to the orientation (position unchanged)
  tilt   ground-truth pose, estimate's roll/pitch error applied to the orientation
  planar   xy + yaw together (coupled: a heading error moves later positions)
  vertical z + tilt together (coupled: a tilted map has height errors growing with distance)
  rigid    the estimate after the best rigid (SE(3)) fit to ground truth over the whole run, i.e. with any
           global misplacement removed and only internal inconsistency left
Single components (z, xy, yaw, tilt) break the coupling and are much worse than the full error; read them
as sensitivities, not as shares of the loss.
Complements pose_sensitivity.py (synthetic errors) with the error a real odometry run actually had.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "mapping"))

from build_map import MapJob, build_maps, load_tum  # noqa: E402
from eval_map_inventory import evaluate  # noqa: E402

from forest_inventory import InventoryConfig  # noqa: E402
from forestgen import Forest  # noqa: E402

KINDS = ("full", "z", "xy", "yaw", "tilt", "planar", "vertical", "rigid")


def rigid_fit(P_e, R_e, P_g):
    """Best rotation + translation (Umeyama, no scale) taking estimated positions onto ground truth."""
    me, mg = P_e.mean(0), P_g.mean(0)
    U, _, Vt = np.linalg.svd((P_g - mg).T @ (P_e - me))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = Rot.from_matrix(U @ D @ Vt)
    return R.apply(P_e - me) + mg, R * R_e


def hybrids(run: Path, source: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """TUM rows (LiDAR frame, world) for each component, at the estimate's timestamps."""
    if source == "fast_lio":
        est = MapJob(Path("/dev/null"), run / "fast_lio.tum", sensor_offset=(0, 0, 0.15), align_to=run / "gt_body.tum")
    else:
        off = json.loads((run / f"metrics_{source}.json").read_text())["time_offset_s"]
        est = MapJob(Path("/dev/null"), run / f"{source}.tum", time_offset=off, align_to=run / "gt_lidar.tum")
    tg, pg, rg = load_tum(run / "gt_lidar.tum")
    t = est.t[(est.t >= tg[0]) & (est.t <= tg[-1])]

    P_g = np.column_stack([np.interp(t, tg, pg[:, k]) for k in range(3)])
    R_g = Slerp(tg, rg)(t)
    P_e = np.column_stack([np.interp(t, est.t, est.pos[:, k]) for k in range(3)])
    R_e = est.slerp(t)
    # orientation error expressed in the world frame: R_e = dR * R_g; split dR into yaw (about world z) and the rest
    dR = R_e * R_g.inv()
    yaw = dR.as_euler("ZYX")[:, 0]
    Rz = Rot.from_euler("z", yaw)
    tilt = Rz.inv() * dR
    out = {
        "full": (P_e, R_e),
        "z": (np.column_stack([P_g[:, :2], P_e[:, 2]]), R_g),
        "xy": (np.column_stack([P_e[:, :2], P_g[:, 2]]), R_g),
        "yaw": (P_g, Rz * R_g),
        "tilt": (P_g, tilt * R_g),
        "planar": (np.column_stack([P_e[:, :2], P_g[:, 2]]), Rz * R_g),
        "vertical": (np.column_stack([P_g[:, :2], P_e[:, 2]]), tilt * R_g),
        "rigid": rigid_fit(P_e, R_e, P_g),
    }
    return t, {k: np.column_stack([t, P, R.as_quat()]) for k, (P, R) in out.items()}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--bag", type=Path, help="default: RUN/bag")
    p.add_argument("--source", default="fast_lio")
    p.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    run = a.run
    forest = Forest.load(next(run.glob("forest_*")))
    cfg = InventoryConfig()
    traj_xy = np.loadtxt(run / "gt_body.tum")[:, 1:3]
    _, rows = hybrids(run, a.source)
    results = {"run": run.name, "source": a.source}
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        tmp = Path(tmp)
        jobs = []
        for k in a.kinds:
            np.savetxt(tmp / f"{k}.tum", rows[k], fmt="%.9f")
            jobs.append(MapJob(tmp / f"map_{k}.npy", tmp / f"{k}.tum"))
        build_maps(a.bag or run / "bag", jobs)
        for k in a.kinds:
            m = np.load(tmp / f"map_{k}.npy")
            _, r = evaluate(m, forest, traj_xy, 8.0, cfg)
            (tmp / f"map_{k}.npy").unlink()
            results[k] = r["all"]
            s = r["all"]
            print(f"[error_decomposition] {k:5s} recall {s['recall']:.3f} precision {s['precision']:.3f} "
                  f"DBH RMSE {100 * (s.get('dbh_rmse_m') or np.nan):.2f} cm pos RMSE {100 * (s.get('pos_rmse_m') or np.nan):.1f} cm",
                  flush=True)
    a.out.write_text(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
