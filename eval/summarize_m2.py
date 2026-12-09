"""Collect M2 odometry metrics and M3 map-inventory metrics from every run into markdown + JSON.

    python eval/summarize_m2.py [--runs experiments/results/m2] [--rerun-inventory]

For each run directory (s<seed>_d<density>[_suffix]) it reads metrics_<method>.json (from run_m2.sh) and runs
eval/eval_map_inventory.py on map_<source>.npy if inventory_<source>.json is missing.
Writes <runs>/summary.md and <runs>/summary.json.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
METHODS = ["fast_lio", "kiss_icp", "kiss_icp_nodeskew"]
MAPS = ["gt", "fast_lio", "kiss_icp", "kiss_icp_nodeskew"]
LABEL = {"gt": "ground-truth poses", "fast_lio": "FAST-LIO2", "kiss_icp": "KISS-ICP", "kiss_icp_nodeskew": "KISS-ICP (no deskew)"}


def run_dirs(root: Path) -> list[Path]:
    return sorted(d for d in root.iterdir() if d.is_dir() and re.match(r"s\d+_d\d+", d.name) and (d / "gt_body.tum").exists())


def ensure_inventory(run: Path, src: str, rerun: bool) -> dict | None:
    m, out = run / f"map_{src}.npy", run / f"inventory_{src}.json"
    if not m.exists():
        return None
    if rerun or not out.exists():
        forest = next(run.glob("forest_*"))
        res = subprocess.run([sys.executable, str(REPO / "eval/eval_map_inventory.py"), "--map", str(m), "--forest", str(forest),
                              "--traj", str(run / "gt_body.tum"), "--out", str(out)], capture_output=True)  # fmt: skip
        if res.returncode != 0:  # e.g. a diverged odometry map spanning hundreds of metres runs out of memory
            print(f"[summary] inventory failed on {m} (exit {res.returncode}), skipped", file=sys.stderr)
            return None
    return json.loads(out.read_text())


def fmt(v, scale=1.0, nd=2):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v * scale:.{nd}f}"


def pairs_section(rows: list[dict]) -> list[str]:
    """Kinematic carrier (s<seed>_d<density>) vs the walking policy (..._policy) on the same plot, all stems."""
    by = {r["run"]: r for r in rows}
    pairs = [(by[n[: -len("_policy")]], r) for n, r in by.items() if n.endswith("_policy") and n[: -len("_policy")] in by]
    if not pairs:
        return []
    L = ["", "## Kinematic carrier vs walking policy (same plot, all stems in plot)", "",
         "| run | motion | path m | FAST-LIO2 ATE cm | end yaw deg | FAST-LIO2 map recall | DBH RMSE cm | pos RMSE cm | GT-pose map recall | GT DBH bias cm |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]  # fmt: skip
    for c, p in sorted(pairs, key=lambda x: (int(x[0]["run"].split("_d")[1]), x[0]["run"])):
        for label, r in (("carrier", c), ("policy", p)):
            m, f, g = r["fast_lio"], r["inv_fast_lio"], r["inv_gt"]
            if not (m and f and g):
                continue
            fa, ga = f["all"], g["all"]
            L.append(f"| {c['run']} | {label} | {m['path_length_m']:.0f} | {fmt(m['ate_rmse_m'], 100, 1)} | {m['end_yaw_err_deg']:+.2f} | "
                     f"{fa['recall']:.3f} | {fmt(fa.get('dbh_rmse_m'), 100)} | {fmt(fa.get('pos_rmse_m'), 100, 1)} | "
                     f"{ga['recall']:.3f} | {fmt(ga.get('dbh_bias_m'), 100)} |")  # fmt: skip
    L += ["", "| density | motion | plots | FAST-LIO2 ATE cm | abs end yaw deg | FAST-LIO2 map recall | DBH RMSE cm | GT-pose map recall |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]  # fmt: skip
    for d in sorted({int(c["run"].split("_d")[1]) for c, _ in pairs}):
        for i, label in ((0, "carrier"), (1, "policy")):
            rs = [pr[i] for pr in pairs if pr[0]["run"].endswith(f"_d{d}") and pr[i]["fast_lio"] and pr[i]["inv_fast_lio"] and pr[i]["inv_gt"]]
            if not rs:
                continue
            dbh = [r["inv_fast_lio"]["all"]["dbh_rmse_m"] for r in rs if "dbh_rmse_m" in r["inv_fast_lio"]["all"]]
            L.append(f"| {d} /ha | {label} | {len(rs)} | {np.mean([r['fast_lio']['ate_rmse_m'] for r in rs]) * 100:.1f} | "
                     f"{np.mean([abs(r['fast_lio']['end_yaw_err_deg']) for r in rs]):.2f} | "
                     f"{np.mean([r['inv_fast_lio']['all']['recall'] for r in rs]):.3f} | {fmt(np.mean(dbh) if dbh else None, 100)} | "
                     f"{np.mean([r['inv_gt']['all']['recall'] for r in rs]):.3f} |")  # fmt: skip
    return L


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=REPO / "experiments/results/m2")
    p.add_argument("--rerun-inventory", action="store_true")
    a = p.parse_args(argv)

    rows = []
    for run in run_dirs(a.runs):
        r = {"run": run.name}
        for meth in METHODS:
            f = run / f"metrics_{meth}.json"
            r[meth] = json.loads(f.read_text()) if f.exists() else None
        for src in MAPS:
            r[f"inv_{src}"] = ensure_inventory(run, src, a.rerun_inventory)
        rows.append(r)

    L = ["# M2 / M3 results", "", "## Odometry (per run)", "",
         "| run | method | path m | ATE RMSE cm | RPE@10 m % | end drift % | end yaw deg |", "| --- | --- | --- | --- | --- | --- | --- |"]  # fmt: skip
    for r in rows:
        for meth in METHODS:
            m = r[meth]
            if m:
                L.append(f"| {r['run']} | {LABEL[meth]} | {m['path_length_m']:.0f} | {fmt(m['ate_rmse_m'], 100, 1)} | "
                         f"{fmt(m['rpe_10m_rmse_pct'])} | {fmt(m['end_drift_pct'])} | {m['end_yaw_err_deg']:+.2f} |")  # fmt: skip

    main_runs = [r for r in rows if re.fullmatch(r"s\d+_d\d+", r["run"])]
    L += ["", "## Odometry, mean over seeds", "", "| density | method | runs | ATE RMSE cm | RPE@10 m % | end drift % |", "| --- | --- | --- | --- | --- | --- |"]
    for d in sorted({int(r["run"].split("_d")[1]) for r in main_runs}):
        for meth in METHODS:
            ms = [r[meth] for r in main_runs if r["run"].endswith(f"_d{d}") and r[meth]]
            if ms:
                L.append(f"| {d} /ha | {LABEL[meth]} | {len(ms)} | {np.mean([m['ate_rmse_m'] for m in ms]) * 100:.1f} | "
                         f"{np.mean([m['rpe_10m_rmse_pct'] for m in ms]):.2f} | {np.mean([m['end_drift_pct'] for m in ms]):.2f} |")  # fmt: skip

    L += ["", "## Inventory on maps (stems within 8 m of the path)", "",
          "| run | map from | GT stems | recall | precision | DBH RMSE cm | DBH bias cm | position RMSE cm | all-plot recall |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]  # fmt: skip
    for r in rows:
        for src in MAPS:
            inv = r[f"inv_{src}"]
            if inv:
                q = inv["reachable"]
                L.append(f"| {r['run']} | {LABEL[src]} | {q['n_gt']} | {q['recall']:.3f} | {q['precision']:.3f} | "
                         f"{fmt(q.get('dbh_rmse_m'), 100)} | {fmt(q.get('dbh_bias_m'), 100)} | {fmt(q.get('pos_rmse_m'), 100)} | "
                         f"{inv['all']['recall']:.3f} |")  # fmt: skip

    L += ["", "## Inventory, mean over seeds (stems within 8 m of the path)", "",
          "| density | map from | runs | recall | precision | DBH RMSE cm | DBH bias cm |", "| --- | --- | --- | --- | --- | --- | --- |"]  # fmt: skip
    for d in sorted({int(r["run"].split("_d")[1]) for r in main_runs}):
        for src in MAPS:
            qs = [r[f"inv_{src}"]["reachable"] for r in main_runs if r["run"].endswith(f"_d{d}") and r[f"inv_{src}"]]
            if qs:
                rm = [q["dbh_rmse_m"] for q in qs if "dbh_rmse_m" in q]
                bs = [q["dbh_bias_m"] for q in qs if "dbh_bias_m" in q]
                L.append(f"| {d} /ha | {LABEL[src]} | {len(qs)} | {np.mean([q['recall'] for q in qs]):.3f} | "
                         f"{np.mean([q['precision'] for q in qs]):.3f} | {fmt(np.mean(rm) if rm else None, 100)} | "
                         f"{fmt(np.mean(bs) if bs else None, 100)} |")  # fmt: skip

    L += pairs_section(rows)
    (a.runs / "summary.md").write_text("\n".join(L) + "\n")
    (a.runs / "summary.json").write_text(json.dumps(rows, indent=2, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
