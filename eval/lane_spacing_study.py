"""How far apart can the coverage lanes be? (M6) Lane spacing vs path length, stem coverage and inventory.

    python eval/lane_spacing_study.py --spacings 5 8 12 16 24 --out experiments/results/m6/lane_spacing.json

Runs on the M2 plots (forest_s*_d* saved in experiments/results/m2/s*_d*) with the geometric scan proxy
(forestgen.synthetic_scan: occlusion by stems, range-dependent density, no odometry error), so it isolates the
path geometry. The Isaac M2 runs use 10 m lanes; on their ground-truth-pose maps every stem is covered all
round (eval/coverage.py), which is what prompted this study.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))

from coverage import stem_coverage  # noqa: E402

from forest_inventory.evaluation import inventory_metrics  # noqa: E402
from forest_inventory.pipeline import InventoryConfig, run_inventory  # noqa: E402
from forestgen import Forest  # noqa: E402
from forestgen.synthetic_scan import ScanConfig, serpentine_path, simulate_scan  # noqa: E402


def one(forest: Forest, spacing: float, seed: int, min_points: int = 20, min_arc: float = 180.0) -> dict:
    cfg = ScanConfig(lane_spacing=spacing, seed=seed)
    vps = serpentine_path(forest, cfg)
    length = float(np.sum(np.linalg.norm(np.diff(vps[:, :2], axis=0), axis=1)))
    cloud = simulate_scan(forest, cfg, viewpoints=vps)
    cov = stem_coverage(cloud, forest)
    arc = np.array([s["arc_deg"] for s in cov])
    pts = np.array([s["points"] for s in cov])
    stems = run_inventory(cloud, InventoryConfig(seed=seed))
    gxy = np.array([[t.x_bh, t.y_bh] for t in forest.trees])
    gd = np.array([t.dbh for t in forest.trees])
    exy = np.array([[s.x, s.y] for s in stems]).reshape(-1, 2)
    ed = np.array([s.dbh for s in stems])
    m = inventory_metrics(gxy, gd, exy, ed)
    return {"lane_spacing_m": spacing, "lanes": int(len(np.unique(np.round(vps[:, 1], 3)))), "path_m": length,
            "covered_frac": float(np.mean((pts >= min_points) & (arc >= min_arc))), "median_arc_deg": float(np.median(arc)),
            "arc_p10_deg": float(np.percentile(arc, 10)), "recall": m["recall"], "precision": m["precision"],
            "dbh_rmse_m": m.get("dbh_rmse_m"), "dbh_bias_m": m.get("dbh_bias_m")}  # fmt: skip


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plots", nargs="+", default=["s1_d300", "s2_d300", "s3_d300", "s1_d800", "s2_d800", "s3_d800"])
    p.add_argument("--spacings", type=float, nargs="+", default=[5, 8, 12, 16, 24])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    rows = []
    for plot in a.plots:
        run = REPO / "experiments/results/m2" / plot
        forest = Forest.load(next(run.glob("forest_*")))
        seed = int(plot.split("_")[0][1:])
        for sp in a.spacings:
            r = one(forest, sp, seed)
            r["plot"] = plot
            rows.append(r)
            print(f"{plot} spacing {sp:4.1f} m: {r['lanes']} lanes, path {r['path_m']:5.0f} m | covered {r['covered_frac']:.2f} "
                  f"arc p10 {r['arc_p10_deg']:.0f} deg | recall {r['recall']:.3f} DBH RMSE {100 * (r['dbh_rmse_m'] or np.nan):.2f} cm",
                  flush=True)  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=2))
    print("\n| lane spacing | lanes | path | covered | recall 300/ha | recall 800/ha | DBH RMSE |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for sp in a.spacings:
        r = [x for x in rows if x["lane_spacing_m"] == sp]
        mean = lambda k, rr=r: float(np.mean([x[k] for x in rr if x[k] is not None]))  # noqa: E731
        rec = lambda d: float(np.mean([x["recall"] for x in r if x["plot"].endswith(d)]))  # noqa: E731
        print(f"| {sp:g} m | {r[0]['lanes']} | {mean('path_m'):.0f} m | {mean('covered_frac'):.2f} | {rec('d300'):.3f} | "
              f"{rec('d800'):.3f} | {100 * mean('dbh_rmse_m'):.2f} cm |")


if __name__ == "__main__":
    main()
