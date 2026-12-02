"""Stem coverage of a map at breast height (M6): how well did the driven path *see* each stem?

    python eval/coverage.py experiments/results/m2/s1_d300 experiments/results/m2/s1_d300_policy ...

For every ground-truth stem, the map points in a ring around its breast-height centre (1.2-1.4 m above the stem
base, radius DBH/2 + 5 cm) are counted, and the ring is split into 36 angular bins of 10 deg. A stem is
'covered' when it has at least --min-points points and at least --min-arc deg of its circumference hit; a circle
fit needs points spread around the stem, so the arc is the more telling number. Uses the ground-truth-pose map
(map_gt.npy) so the result measures the path and the sensor, not the odometry.
Also reports, per run, whether the inventory on that map found the stem (inventory_gt.stems.csv matched by
distance), to show how coverage relates to detection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forestgen import Forest  # noqa: E402


def stem_coverage(map_pts: np.ndarray, forest: Forest, band=(1.2, 1.4), margin=0.05, bins=36) -> list[dict]:
    kd = cKDTree(map_pts[:, :2])
    out = []
    for t in forest.trees:
        r = t.dbh / 2 + margin
        idx = kd.query_ball_point([t.x_bh, t.y_bh], r)
        p = map_pts[idx]
        p = p[(p[:, 2] >= t.z_base + band[0]) & (p[:, 2] <= t.z_base + band[1])] if len(p) else p
        if len(p):
            ang = np.arctan2(p[:, 1] - t.y_bh, p[:, 0] - t.x_bh)
            hit = np.unique(((ang + np.pi) / (2 * np.pi) * bins).astype(int) % bins)
        else:
            hit = []
        out.append({"tree_id": t.tree_id, "dbh": t.dbh, "points": int(len(p)), "arc_deg": 360.0 * len(hit) / bins})
    return out


def detected(run: Path, forest: Forest, source: str = "gt", gate: float = 0.5) -> np.ndarray:
    f = run / f"inventory_{source}.stems.csv"
    if not f.exists():
        return np.full(len(forest.trees), np.nan)
    import csv

    with open(f) as fh:
        est = np.array([[float(r["x"]), float(r["y"])] for r in csv.DictReader(fh)]).reshape(-1, 2)
    g = np.array([[t.x_bh, t.y_bh] for t in forest.trees])
    if not len(est):
        return np.zeros(len(g))
    d, _ = cKDTree(est).query(g)
    return (d <= np.maximum(gate, [t.dbh / 2 for t in forest.trees])).astype(float)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--min-points", type=int, default=20)
    p.add_argument("--min-arc", type=float, default=180.0)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    summary = {}
    print("| run | stems | covered (>= %d pts, >= %.0f deg) | median arc | detected on GT map | detected if covered / not |"
          % (a.min_points, a.min_arc))
    print("| --- | --- | --- | --- | --- | --- |")
    for run in a.runs:
        m = run / "map_gt.npy"
        if not m.exists():
            continue
        forest = Forest.load(next(run.glob("forest_*")))
        c = forest.config
        cov = stem_coverage(np.load(m), forest)
        det = detected(run, forest)
        inside = np.array([0 <= t.x_bh <= c.size_x and 0 <= t.y_bh <= c.size_y for t in forest.trees])
        arc = np.array([s["arc_deg"] for s in cov])[inside]
        pts = np.array([s["points"] for s in cov])[inside]
        ok = (pts >= a.min_points) & (arc >= a.min_arc)
        det = det[inside]
        d_cov = float(np.nanmean(det[ok])) if ok.any() else float("nan")
        d_unc = float(np.nanmean(det[~ok])) if (~ok).any() else float("nan")
        summary[run.name] = {"stems": int(inside.sum()), "covered_frac": float(ok.mean()), "median_arc_deg": float(np.median(arc)),
                             "median_points": float(np.median(pts)), "detected_frac": float(np.nanmean(det)),
                             "detected_if_covered": d_cov, "detected_if_not_covered": d_unc, "n_not_covered": int((~ok).sum())}  # fmt: skip
        s = summary[run.name]
        print(f"| {run.name} | {s['stems']} | {s['covered_frac']:.2f} | {s['median_arc_deg']:.0f} deg | {s['detected_frac']:.2f} | "
              f"{d_cov:.2f} / {d_unc:.2f} (n={s['n_not_covered']}) |", flush=True)  # fmt: skip
    if a.out:
        a.out.write_text(json.dumps({"min_points": a.min_points, "min_arc_deg": a.min_arc, "runs": summary}, indent=2))


if __name__ == "__main__":
    main()
