"""Inventory on an accumulated map, scored against the plot's ground truth (M3).

    python eval/eval_map_inventory.py --map RUN/map_fast_lio.npy --forest RUN/forest_s1_d300 \
        --traj RUN/gt_body.tum --out RUN/inventory_fast_lio.json

The DTM is built from the map itself (as in the field); --true-dtm uses the generator's terrain instead,
to separate DTM error from the rest. Scores are reported for
  all       every stem in the plot
  reachable stems within --reach m of the driven path (what the sensor could have seen well)
Estimates are restricted to the same region as the ground truth they are compared with.

--preset real|simtuned applies the cluttered-cloud options from eval/eval_laut.py (local RANSAC, local inlier
ratio, multi-slice consistency) with the inlier band measured on the map (band_from_cloud: about 1.6 cm, so the
2 cm floor, on ground-truth-pose maps and 3 cm on FAST-LIO2 maps); r_min stays as given.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from forest_inventory import InventoryConfig, inventory_metrics, run_inventory  # noqa: E402
from forest_inventory.evaluation import metrics_markdown  # noqa: E402
from forest_inventory.ground import Dtm  # noqa: E402
from forest_inventory.io import load_points  # noqa: E402
from forest_inventory.pipeline import save_stems  # noqa: E402
from forestgen import Forest  # noqa: E402


def true_dtm(forest: Forest, cell: float = 0.25, margin: float = 5.0) -> Dtm:
    c = forest.config
    nx, ny = int((c.size_x + 2 * margin) / cell), int((c.size_y + 2 * margin) / cell)
    xs = -margin + cell * (np.arange(nx) + 0.5)
    ys = -margin + cell * (np.arange(ny) + 0.5)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return Dtm(-margin, -margin, cell, forest.terrain.height(X, Y))


def evaluate(map_pts, forest, traj_xy, reach, cfg, dtm=None):
    t0 = time.perf_counter()
    stems = run_inventory(map_pts, cfg, dtm=dtm)
    runtime = time.perf_counter() - t0
    gxy = np.array([[t.x_bh, t.y_bh] for t in forest.trees])
    gd = np.array([t.dbh for t in forest.trees])
    exy = np.array([[s.x, s.y] for s in stems]).reshape(-1, 2)
    ed = np.array([s.dbh for s in stems])
    c = forest.config
    in_plot = lambda xy: (xy[:, 0] >= 0) & (xy[:, 0] <= c.size_x) & (xy[:, 1] >= 0) & (xy[:, 1] <= c.size_y)  # noqa: E731

    def near(xy):
        if not len(xy):
            return np.zeros(0, bool)
        d = np.min(np.linalg.norm(xy[:, None, :] - traj_xy[None, ::20, :], axis=2), axis=1)
        return d <= reach

    out = {"runtime_s": runtime, "map_points": int(len(map_pts))}
    for name, gm, em in (("all", in_plot(gxy), in_plot(exy) if len(exy) else np.zeros(0, bool)),
                         ("reachable", near(gxy), near(exy))):  # fmt: skip
        out[name] = inventory_metrics(gxy[gm], gd[gm], exy[em], ed[em])
    return stems, out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--map", type=Path, required=True)
    p.add_argument("--forest", type=Path, required=True)
    p.add_argument("--traj", type=Path, required=True, help="ground-truth TUM trajectory (defines 'reachable')")
    p.add_argument("--reach", type=float, default=8.0)
    p.add_argument("--true-dtm", action="store_true")
    p.add_argument("--preset", choices=["sim", "real", "simtuned"], default="sim")
    for f in fields(InventoryConfig):
        if isinstance(f.default, tuple):
            continue
        p.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)

    cfg = InventoryConfig(**{f.name: getattr(a, f.name) for f in fields(InventoryConfig) if hasattr(a, f.name)})
    if a.preset != "sim":
        from eval_laut import CONFIGS  # noqa: PLC0415

        cfg = replace(CONFIGS[a.preset]("TLS"), r_min=cfg.r_min, seed=cfg.seed, band_from_cloud=True, min_radius_noise_k=cfg.min_radius_noise_k)
    forest = Forest.load(a.forest)
    pts = load_points(a.map)
    traj_xy = np.loadtxt(a.traj)[:, 1:3]
    stems, res = evaluate(pts, forest, traj_xy, a.reach, cfg, true_dtm(forest) if a.true_dtm else None)
    res.update(map=str(a.map), preset=a.preset, true_dtm=a.true_dtm, reach_m=a.reach, config=asdict(cfg))
    print(f"### {a.map.name}{' (true DTM)' if a.true_dtm else ''}: {len(pts)} pts, {res['runtime_s']:.1f} s")
    print(metrics_markdown(res["reachable"], title=f"reachable (<= {a.reach:g} m)"))
    print(f"all stems in plot: recall {res['all']['recall']:.3f}, precision {res['all']['precision']:.3f}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=2, default=float))
        save_stems(stems, a.out.with_suffix(".stems.csv"))


if __name__ == "__main__":
    main()
