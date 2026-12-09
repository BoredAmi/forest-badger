"""Does the simulation reproduce the real-scan failure? (M4 follow-up)

    python eval/clutter_study.py --out experiments/results/m4/clutter_study.json

On LAUT (eval/eval_laut.py) the pipeline tuned in simulation found a third of the stems with 40 % false positives:
real breast-height clusters hold leafy regrowth and low branches that the simulated forests lacked, and handheld
SLAM stems carry 3 cm noise. forestgen now has both (saplings_per_ha with leafy crowns, branches_per_tree). This
runs the six M2 plot configurations through the geometric scan proxy (forestgen.synthetic_scan) with and without
that clutter, at 1 and 3 cm noise, and scores the simulation settings against the real-data settings
(eval_laut.real_cfg with the inlier band matched to the noise).

--gate-grid instead grids the real-data gates (min local inlier ratio x consistency_min x consistency_radius_tol)
on the cluttered plots with the LAUT DBH distribution and 3 cm noise, ranked by acc = recall * (2 - 1/precision)
(= (TP - FP) / n_ref, the LAUT paper's accuracy). The winner is eval_laut.py --config simtuned. --floor-k 1.5 repeats it with the resolution floor
(InventoryConfig.min_radius_noise_k) and also tries consistency_min 4.

--laut-dbh draws stems from the LAUT size distribution (DBH >= 5 cm: mean 19 cm, sd 13 cm, a quarter below
8.4 cm) instead of the M2 one (mean 28 cm, min 7 cm), with r_min = 2.5 cm for both settings, as on LAUT.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))

from eval_laut import SIM_CFG, real_cfg  # noqa: E402

from forest_inventory import InventoryConfig, inventory_metrics, run_inventory  # noqa: E402
from forestgen import ForestConfig, generate_forest  # noqa: E402
from forestgen.synthetic_scan import ScanConfig, simulate_scan  # noqa: E402

PLOTS = [(1, 300), (2, 300), (3, 300), (1, 800), (2, 800), (3, 800)]
CLUTTER = {"none": {}, "saplings+branches": {"saplings_per_ha": 2000.0, "branches_per_tree": 4.0}}


LAUT_DBH = {"dbh_mean": 0.19, "dbh_std": 0.13, "dbh_min": 0.05}


def configs(noise: float, r_min: float) -> dict[str, InventoryConfig]:
    band = max(0.02, noise)
    real = replace(real_cfg("PLS"), ransac_thresh=band, max_rmse=max(band, SIM_CFG.max_rmse), inlier_local_margin=band)
    return {"simulation settings": replace(InventoryConfig(), r_min=r_min), "real-data settings": replace(real, r_min=r_min)}


def gate_grid(out: Path, floor_k: float = 0.0) -> None:
    base = replace(configs(0.03, 0.025)["real-data settings"], min_radius_noise_k=floor_k)
    data = []
    for seed, dens in PLOTS:
        f = generate_forest(ForestConfig(seed=seed, density_per_ha=dens, **CLUTTER["saplings+branches"], **LAUT_DBH))
        gt = (np.array([[t.x_bh, t.y_bh] for t in f.trees]), np.array([t.dbh for t in f.trees]))
        data.append((gt, simulate_scan(f, ScanConfig(seed=seed, range_noise=0.03, lane_spacing=10.0))))
    rows = []
    for mir, cmin, rtol in itertools.product([0.5, 0.6, 0.7], [2, 3, 4] if floor_k else [2, 3], [0.3, 0.5]):
        cfg = replace(base, min_inlier_ratio=mir, consistency_min=cmin, consistency_radius_tol=rtol)
        ms = []
        for (gxy, gd), cloud in data:
            st = run_inventory(cloud, cfg)
            ms.append(inventory_metrics(gxy, gd, np.array([[s.x, s.y] for s in st]).reshape(-1, 2), np.array([s.dbh for s in st])))
        rec, prec = np.mean([m["recall"] for m in ms]), np.mean([m["precision"] for m in ms])
        row = {"min_inlier_ratio": mir, "consistency_min": cmin, "consistency_radius_tol": rtol, "recall": rec,
               "recall_dbh_lt_15cm": np.mean([m["recall_by_dbh_class"]["0-15cm"] for m in ms]), "precision": prec,
               "acc": rec * (2 - 1 / prec), "dbh_rmse_cm": 100 * np.nanmean([m.get("dbh_rmse_m", np.nan) for m in ms])}  # fmt: skip
        rows.append(row)
        print(" ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, default=float))
    best = max(rows, key=lambda r: r["acc"])
    print("best by acc:", best)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--noise", type=float, nargs="+", default=[0.01, 0.03])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--laut-dbh", action="store_true")
    p.add_argument("--gate-grid", action="store_true")
    p.add_argument("--floor-k", type=float, default=0.0, help="--gate-grid with the resolution floor (min_radius_noise_k)")
    a = p.parse_args(argv)
    if a.gate_grid:
        return gate_grid(a.out, a.floor_k)
    dbh_kw = LAUT_DBH if a.laut_dbh else {}
    r_min = 0.025 if a.laut_dbh else InventoryConfig().r_min  # simulated M2 forests start at DBH 7 cm
    rows = []
    for seed, dens in PLOTS:
        for cl, kw in CLUTTER.items():
            f = generate_forest(ForestConfig(seed=seed, density_per_ha=dens, **kw, **dbh_kw))
            gxy = np.array([[t.x_bh, t.y_bh] for t in f.trees])
            gd = np.array([t.dbh for t in f.trees])
            for noise in a.noise:
                cloud = simulate_scan(f, ScanConfig(seed=seed, range_noise=noise, lane_spacing=10.0))
                for name, cfg in configs(noise, r_min).items():
                    st = run_inventory(cloud, replace(cfg, seed=seed))
                    m = inventory_metrics(gxy, gd, np.array([[s.x, s.y] for s in st]).reshape(-1, 2), np.array([s.dbh for s in st]))
                    small = gd < 0.10
                    rows.append({"plot": f"s{seed}_d{dens}", "clutter": cl, "noise_m": noise, "settings": name, "frac_small": float(small.mean()), **m})
                    print(f"s{seed}_d{dens} {cl:17s} noise {100 * noise:.0f} cm {name:19s}: recall {m['recall']:.3f} "
                          f"precision {m['precision']:.3f} DBH RMSE {100 * m.get('dbh_rmse_m', np.nan):.2f} cm", flush=True)  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=2, default=float))
    print("\n| clutter | noise | settings | recall | precision | DBH RMSE |\n| --- | --- | --- | --- | --- | --- |")
    for cl in CLUTTER:
        for noise in a.noise:
            for name in configs(noise, r_min):
                r = [x for x in rows if x["clutter"] == cl and x["noise_m"] == noise and x["settings"] == name]
                rm = [x["dbh_rmse_m"] for x in r if "dbh_rmse_m" in x]
                print(f"| {cl} | {100 * noise:.0f} cm | {name} | {np.mean([x['recall'] for x in r]):.3f} | "
                      f"{np.mean([x['precision'] for x in r]):.3f} | {100 * np.mean(rm) if rm else float('nan'):.2f} cm |")


if __name__ == "__main__":
    main()
