"""Compare policy-run variants of the six M2 plots (FAST-LIO2 maps, all stems in the plot).

    python eval/compare_fastlio_init.py                                   # start-fix comparison (default)
    python eval/compare_fastlio_init.py --variants policy policy_init1s policy_gait

Variants are run-directory suffixes (experiments/results/m2/s<seed>_d<density>_<suffix>):
  policy         forest + turn policy, FAST-LIO2 started during the spawn drop (original batch)
  policy_init1s  same policy, FAST-LIO2 started at sim t = 1 s (after the robot settles)
  policy_gait_turn03  gait-shaped policy, t = 1 s, follower lane-end turns at 0.3 m/s + 0.8 rad/s (as before)
  policy_gait    gait-shaped policy, t = 1 s, turns at 0.5 m/s + 0.7 rad/s and walking >= 0.5 m/s (the new policy
                 shuffles without lifting its feet below ~0.5 m/s and stalled in a 0.3 m/s turn on s3_d800)
Per plot and variant: route completed, tilt (eval/tilt_offset.py), height error, FAST-LIO2 map recall /
precision, DBH RMSE, stem position RMSE, and recall on the ground-truth-pose map. Only plots where every variant
has an inventory are tabled.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tilt_offset import tilt_series  # noqa: E402

M2 = Path(__file__).resolve().parents[1] / "experiments" / "results" / "m2"
PLOTS = ["s1_d300", "s2_d300", "s3_d300", "s1_d800", "s2_d800", "s3_d800"]
LABELS = {"policy": "t = 0", "policy_init1s": "t = 1 s", "policy_gait_turn03": "gait policy, turns 0.3 m/s",
          "policy_gait": "gait policy, turns 0.5 m/s",
          "policy_gait_shrub": "gait policy, final planner (shrubs avoided)"}


def row(run: Path) -> dict | None:
    inv = run / "inventory_fast_lio.json"
    if not inv.exists():
        return None
    t, tilt, dz = tilt_series(run / "gt_body.tum", run / "fast_lio.tum")
    a = json.loads(inv.read_text())["all"]
    gt = run / "inventory_gt.json"
    sim = run / "sim_result.json"
    return {"done": json.loads(sim.read_text()).get("path_completed", False) if sim.exists() else None,
            "tilt": float(np.median(tilt[t > 20])), "dz": float(np.sqrt(np.mean(dz**2))),
            "recall": a["recall"], "precision": a["precision"], "dbh": 100 * a["dbh_rmse_m"], "pos": 100 * a["pos_rmse_m"],
            "gt_recall": json.loads(gt.read_text())["all"]["recall"] if gt.exists() else np.nan}  # fmt: skip


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", nargs="+", default=["policy", "policy_init1s"])
    a = p.parse_args(argv)
    print("| plot | variant | route | tilt | height RMS | recall | precision | DBH RMSE | position RMSE | GT-pose recall |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    per = {v: [] for v in a.variants}
    for plot in PLOTS:
        rows = {v: row(M2 / f"{plot}_{v}") for v in a.variants}
        if any(r is None for r in rows.values()):
            continue
        for k, (v, r) in enumerate(rows.items()):
            per[v].append(r)
            done = "done" if r["done"] else ("—" if r["done"] is None else "not done")
            print(f"| {plot if k == 0 else ''} | {LABELS.get(v, v)} | {done} | {r['tilt']:.2f}° | {r['dz']:.2f} m | {r['recall']:.3f} | "
                  f"{r['precision']:.3f} | {r['dbh']:.2f} cm | {r['pos']:.1f} cm | {r['gt_recall']:.3f} |")  # fmt: skip
    for v, rs in per.items():
        if rs:
            m = {k: np.mean([r[k] for r in rs]) for k in ("tilt", "dz", "recall", "precision", "dbh", "pos", "gt_recall")}
            print(f"| mean ({len(rs)} plots) | {LABELS.get(v, v)} | {sum(bool(r['done']) for r in rs)}/{len(rs)} | {m['tilt']:.2f}° | "
                  f"{m['dz']:.2f} m | {m['recall']:.3f} | {m['precision']:.3f} | {m['dbh']:.2f} cm | {m['pos']:.1f} cm | {m['gt_recall']:.3f} |")  # fmt: skip


if __name__ == "__main__":
    main()
