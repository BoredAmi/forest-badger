"""End-to-end run on the geometric scan proxy: generate -> scan -> inventory -> metrics.

    python eval/run_synthetic.py --seeds 1 2 3 --densities 300 600 --out experiments/results/synthetic

The input here is the world-frame proxy cloud, so there is no odometry drift. These numbers are an
upper bound on what the Isaac + LIO pipeline (M2) can reach on the same worlds.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from forest_inventory.evaluation import inventory_metrics, metrics_markdown
from forest_inventory.pipeline import InventoryConfig, run_inventory, save_stems
from forestgen import ForestConfig, generate_forest
from forestgen.synthetic_scan import ScanConfig, simulate_scan


def run_one(seed: int, density: float, size: float, noise: float, out: Path) -> dict:
    forest = generate_forest(ForestConfig(seed=seed, density_per_ha=density, size_x=size, size_y=size))
    forest.save(out)
    t0 = time.perf_counter()
    cloud = simulate_scan(forest, ScanConfig(seed=seed, range_noise=noise))
    t_scan = time.perf_counter() - t0
    np.save(out / "cloud.npy", cloud)

    t0 = time.perf_counter()
    stems = run_inventory(cloud, InventoryConfig(seed=seed))
    t_inv = time.perf_counter() - t0
    save_stems(stems, out / "stems.csv")

    gxy = np.array([[t.x_bh, t.y_bh] for t in forest.trees])
    gd = np.array([t.dbh for t in forest.trees])
    exy = np.array([[s.x, s.y] for s in stems]).reshape(-1, 2)
    ed = np.array([s.dbh for s in stems])
    m = inventory_metrics(gxy, gd, exy, ed)
    m.update(seed=seed, density_per_ha=density, n_points=int(len(cloud)), scan_s=t_scan, inventory_s=t_inv)
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    return m


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--densities", type=float, nargs="+", default=[300.0, 600.0])
    p.add_argument("--size", type=float, default=50.0)
    p.add_argument("--noise", type=float, default=0.01)
    p.add_argument("--out", type=Path, default=Path("experiments/results/synthetic"))
    args = p.parse_args(argv)

    rows = []
    for d in args.densities:
        for s in args.seeds:
            m = run_one(s, d, args.size, args.noise, args.out / f"d{int(d)}_s{s}")
            rows.append(m)
            print(f"\n### density {d:.0f}/ha, seed {s}  ({m['n_points']} pts, inventory {m['inventory_s']:.1f} s)")
            print(metrics_markdown(m))

    print("\n### Summary (mean over seeds)")
    print("| density /ha | P | R | F1 | DBH RMSE cm | DBH bias cm | pos RMSE cm |")
    print("|---|---|---|---|---|---|---|")
    for d in args.densities:
        r = [m for m in rows if m["density_per_ha"] == d]

        def mean(k):
            return np.mean([m[k] for m in r if k in m])

        print(
            f"| {d:.0f} | {mean('precision'):.3f} | {mean('recall'):.3f} | {mean('f1'):.3f} | "
            f"{100 * mean('dbh_rmse_m'):.2f} | {100 * mean('dbh_bias_m'):+.2f} | {100 * mean('pos_rmse_m'):.2f} |"
        )
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
