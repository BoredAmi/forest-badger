"""Inventory on real forest scans: the LAUT plots (M4).

    python eval/eval_laut.py --scanner PLS --out experiments/results/m4/laut_pls.json
    python eval/eval_laut.py --scanner TLS --plots 1 3 4 --out experiments/results/m4/laut_tls.json

LAUT (Gollob, Ritter, Nothdurft 2020; Zenodo 3698956, CC BY 4.0): 20 circular plots of 20 m radius in Austrian
mixed forest, field-measured DBH, and clouds from a handheld SLAM scanner (PLS, GeoSLAM ZEB Horizon, all 20
plots) and a static scanner (TLS, FARO Focus3D, 17 plots). Clouds and the field
reference share a local frame centred on the plot centre (checked by overlaying the reference stems on the
breast-height slice), so no registration is needed.

The same forest_inventory pipeline as on the simulated maps runs on each cloud. Three configurations:
  --config sim   the simulation defaults, only r_min = 2.5 cm (the reference starts at DBH 5 cm, the
                 simulated forests at 6 cm). On real clouds a stem's breast-height cluster also holds branches,
                 regrowth and shrubs, and this finds about a third of the trees (PLS plot 1: dr 36 %).
  --config real  (default) the options added for real clouds, all off in the simulation defaults:
                 - RANSAC samples circle triples locally (0.5 m), 1000 iterations, so a stem that is a small
                   share of a cluttered cluster still gets sampled;
                 - the inlier ratio is measured over points within r + band of the centre, not the whole cluster;
                 - multi-slice consistency: the circle must recur (centre and radius) in >= 3 of 5 bands between
                   0.8 and 2.0 m, which removes circles strung through clutter;
                 - inlier band = max(2 cm, the scanner's stem-surface noise), measured on the tuning plots as the
                   robust sigma of residuals around large stems: PLS 3.0 cm (ZEB Horizon spec +-3 cm), TLS 0.9 cm;
                 - min local inlier ratio 0.7.
                 These were chosen on PLS plots 1-4 only (eval/eval_laut.py --plots 1 2 3 4); plots 5-20 are held
                 out and reported separately.
  --config simtuned  the real-data options with the two gates that LAUT plots 1-4 chose (consistency_min,
                 consistency_radius_tol) re-chosen in simulation instead: the cluttered forestgen plots (saplings +
                 branches, LAUT DBH distribution, 3 cm noise; eval/clutter_study.py) pick >= 2 agreeing bands and a
                 +-50 % radius tolerance. Run once on all plots with no real-data tuning.
  --config simfloor  simtuned plus the resolution floor (r >= 1.5 x band: PLS DBH >= 9 cm, TLS >= 6 cm), which
                 removed the sapling false positives on the cluttered Isaac FAST-LIO2 map.

Scoring follows the dataset paper so its published numbers can sit next to ours:
  - reference: trees with measured DBH >= 5 cm inside the 20 m radius;
  - trees recorded with DBH = 4.0 cm are small trees whose DBH was not measured (741 of them): a detection
    that matches one counts neither as a hit nor as a false positive;
  - detections are kept inside the 20 m radius;
  - detection rate dr = TP / n_ref (= recall), commission c = FP / (TP + FP), accuracy acc = (TP - FP) / n_ref.
The paper's own per-tree results (detection_PLS/TLS, d_circ_PLS/TLS in reference_data.csv) are scored with the
same code, as the baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forest_inventory import InventoryConfig, inventory_metrics, match_stems, run_inventory  # noqa: E402
from forest_inventory.io import load_points, voxel_downsample  # noqa: E402
from forest_inventory.pipeline import save_stems  # noqa: E402

PLOT_RADIUS = 20.0
PLACEHOLDER_DBH = 0.04  # "small tree, DBH not measured"
TUNING_PLOTS = (1, 2, 3, 4)
SIM_CFG = replace(InventoryConfig(), r_min=0.025)
NOISE_M = {"PLS": 0.030, "TLS": 0.009}  # robust sigma of stem-surface residuals, PLS/TLS plots 1-4


def real_cfg(scanner: str) -> InventoryConfig:
    band = max(0.02, NOISE_M[scanner])
    return replace(SIM_CFG, ransac_thresh=band, max_rmse=max(band, SIM_CFG.max_rmse), inlier_local_margin=band,
                   min_inlier_ratio=0.7, ransac_sample_radius=0.5, ransac_iterations=1000, consistency_min=3,
                   consistency_slices=((0.8, 1.0), (1.0, 1.2), (1.4, 1.6), (1.6, 1.8), (1.8, 2.0)))  # fmt: skip


def simtuned_cfg(scanner: str) -> InventoryConfig:
    return replace(real_cfg(scanner), consistency_min=2, consistency_radius_tol=0.5)


def simfloor_cfg(scanner: str) -> InventoryConfig:
    return replace(simtuned_cfg(scanner), min_radius_noise_k=1.5)


CONFIGS = {"real": real_cfg, "sim": lambda scanner: SIM_CFG, "simtuned": simtuned_cfg, "simfloor": simfloor_cfg}
LAUT_CFG = SIM_CFG  # kept for scratch scripts


def load_reference(path: Path) -> dict[int, dict]:
    """plot_id -> {'xy', 'dbh' (m), 'slope', 'baseline': {scanner: (detected bool, dbh_est m)}} for trees with a DBH."""
    out: dict[int, dict] = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["dbh"] == "NA":  # the paper's own false detections
                continue
            p = out.setdefault(int(r["plot_id"]), {"xy": [], "dbh": [], "slope": float(r["slope"]), "base": {"PLS": [], "TLS": []},
                                                   "in": {"PLS": [], "TLS": []}})  # fmt: skip
            p["xy"].append((float(r["X"]), float(r["Y"])))
            p["dbh"].append(float(r["dbh"]) / 100)
            for sc in ("PLS", "TLS"):  # which scanner's assessment the tree belongs to ("PLS/TLS", "PLS" or "TLS")
                p["in"][sc].append(sc in r["scanner"])
            for sc in ("PLS", "TLS"):
                det, d = r[f"detection_{sc}"], r[f"d_circ_{sc}"]
                p["base"][sc].append((det == "correct" if det != "NA" else None, float(d) / 100 if d != "NA" else np.nan))
    for p in out.values():
        p["xy"], p["dbh"] = np.array(p["xy"]), np.array(p["dbh"])
        p["in"] = {sc: np.array(v) for sc, v in p["in"].items()}
    return out


def for_scanner(ref: dict, scanner: str) -> dict:
    """The reference as assessed for one scanner (trees the paper scored for it)."""
    k = ref["in"][scanner]
    return {**ref, "xy": ref["xy"][k], "dbh": ref["dbh"][k], "base": {scanner: [b for b, kk in zip(ref["base"][scanner], k) if kk]}}


def baseline_false(path: Path, plot: int, scanner: str) -> int:
    with open(path) as f:
        return sum(1 for r in csv.DictReader(f) if int(r["plot_id"]) == plot and r[f"detection_{scanner}"] == "false")


CLASSES = (("5-10", 0.05, 0.10), ("10-20", 0.10, 0.20), ("20-30", 0.20, 0.30), (">30", 0.30, 9.0))


def detail(gd: np.ndarray, hit: np.ndarray, err: np.ndarray) -> dict:
    """Per-class [n, detected] and the per-tree DBH errors (cm), for pooling over plots."""
    return {"cls": {c: [int(((gd >= lo - 1e-9) & (gd < hi - 1e-9)).sum()), int((hit & (gd >= lo - 1e-9) & (gd < hi - 1e-9)).sum())]
                    for c, lo, hi in CLASSES},
            "err_cm": [round(100 * float(e), 2) for e in err]}  # fmt: skip


def score(ref: dict, est_xy: np.ndarray, est_dbh: np.ndarray) -> dict:
    """Paper-style scoring: placeholder trees absorb detections but are not targets."""
    inside = np.hypot(ref["xy"][:, 0], ref["xy"][:, 1]) <= PLOT_RADIUS
    gxy, gd = ref["xy"][inside], ref["dbh"][inside]
    keep = np.hypot(est_xy[:, 0], est_xy[:, 1]) <= PLOT_RADIUS if len(est_xy) else np.zeros(0, bool)
    est_xy, est_dbh = est_xy[keep], est_dbh[keep]
    ph = gd <= PLACEHOLDER_DBH + 1e-9
    absorbed = {e for g, e in match_stems(gxy, gd, est_xy) if ph[g]}
    k = np.array([i not in absorbed for i in range(len(est_xy))], bool)
    m = inventory_metrics(gxy[~ph], gd[~ph], est_xy[k], est_dbh[k])
    pairs = match_stems(gxy[~ph], gd[~ph], est_xy[k])
    hit = np.zeros((~ph).sum(), bool)
    hit[[g for g, _ in pairs]] = True
    m.update(detail(gd[~ph], hit, np.array([est_dbh[k][e] - gd[~ph][g] for g, e in pairs])))
    m.update(n_small_detected=len(absorbed), dr=100 * m["recall"], c=100 * (1 - m["precision"]) if m["n_est"] else 0.0,
             acc=100 * (m["tp"] - m["fp"]) / max(m["n_gt"], 1))  # fmt: skip
    return m


def score_baseline(ref: dict, scanner: str, n_false: int) -> dict:
    """The dataset paper's own result on this plot, from its per-tree columns."""
    inside = np.hypot(ref["xy"][:, 0], ref["xy"][:, 1]) <= PLOT_RADIUS
    meas = inside & (ref["dbh"] > PLACEHOLDER_DBH + 1e-9)
    det = np.array([b[0] for b in ref["base"][scanner]], dtype=object)[meas]
    dest = np.array([b[1] for b in ref["base"][scanner]])[meas]
    if any(d is None for d in det):
        return {}
    det = det.astype(bool)
    tp = int(det.sum())
    err = dest[det] - ref["dbh"][meas][det]
    err = err[np.isfinite(err)]
    n = int(meas.sum())
    hit = det.copy()
    return {**detail(ref["dbh"][meas], hit, err), "n_gt": n, "tp": tp, "fp": n_false, "recall": tp / n, "precision": tp / (tp + n_false) if tp + n_false else 0.0,
            "dbh_rmse_m": float(np.sqrt(np.mean(err**2))), "dbh_bias_m": float(np.mean(err)),
            "dr": 100 * tp / n, "c": 100 * n_false / (tp + n_false), "acc": 100 * (tp - n_false) / n}  # fmt: skip


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path.home() / "datasets/laut")
    p.add_argument("--scanner", choices=["PLS", "TLS"], default="PLS")
    p.add_argument("--plots", type=int, nargs="+")
    p.add_argument("--voxel", type=float, default=0.02, help="voxel size (m); keeps one original point per voxel")
    p.add_argument("--config", choices=list(CONFIGS), default="real")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)

    refs = load_reference(a.root / "reference_data.csv")
    plots = a.plots or sorted(int(f.stem) for f in (a.root / a.scanner).glob("*.laz"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    stem_dir = a.out.with_suffix("")
    stem_dir.mkdir(exist_ok=True)
    cfg = CONFIGS[a.config](a.scanner)
    res = json.loads(a.out.read_text()) if a.out.exists() else {"config_name": a.config, "config": asdict(cfg), "voxel_m": a.voxel, "plots": {}}
    for plot in plots:
        if str(plot) in res["plots"]:
            continue
        t0 = time.perf_counter()
        pts = voxel_downsample(load_points(a.root / a.scanner / f"{plot}.laz"), a.voxel)
        t1 = time.perf_counter()
        stems = run_inventory(pts, cfg)
        t2 = time.perf_counter()
        save_stems(stems, stem_dir / f"plot{plot}_stems.csv")
        exy = np.array([[s.x, s.y] for s in stems]).reshape(-1, 2)
        ed = np.array([s.dbh for s in stems])
        ref = for_scanner(refs[plot], a.scanner)
        ours = score(ref, exy, ed)
        base = score_baseline(ref, a.scanner, baseline_false(a.root / "reference_data.csv", plot, a.scanner))
        res["plots"][str(plot)] = {"slope_pct": ref["slope"], "points": int(len(pts)), "load_s": t1 - t0, "inventory_s": t2 - t1,
                                   "ours": ours, "paper": base}  # fmt: skip
        a.out.write_text(json.dumps(res, indent=2, default=float))
        rm = lambda m: 100 * m["dbh_rmse_m"] if m.get("dbh_rmse_m") is not None else np.nan  # noqa: E731
        print(f"{a.scanner} plot {plot:2d} (slope {ref['slope']:.0f} %, {ours['n_gt']} trees): ours dr {ours['dr']:5.1f} c {ours['c']:4.1f} "
              f"DBH RMSE {rm(ours):.2f} cm bias {100 * ours.get('dbh_bias_m', np.nan):+.2f} | paper dr {base.get('dr', np.nan):5.1f} "
              f"c {base.get('c', np.nan):4.1f} DBH RMSE {rm(base):.2f} cm | {len(pts) / 1e6:.1f} M pts, {t2 - t1:.0f} s", flush=True)  # fmt: skip
    print_summary(res, a.scanner)


def print_summary(res: dict, scanner: str) -> None:
    for name, sel in (("all plots", lambda p: True), ("tuning plots 1-4", lambda p: p in TUNING_PLOTS),
                      ("held-out plots 5-20", lambda p: p not in TUNING_PLOTS)):  # fmt: skip
        rows = [r for p, r in res["plots"].items() if sel(int(p))]
        if rows:
            print(f"\n{scanner}, {name}:")
            summary_table(rows, scanner)


def summary_table(rows: list[dict], scanner: str) -> None:
    def pooled(key):
        ms = [r[key] for r in rows if r[key]]
        tp, fp, n = sum(m["tp"] for m in ms), sum(m["fp"] for m in ms), sum(m["n_gt"] for m in ms)
        e = np.concatenate([m["err_cm"] for m in ms]) if ms else np.zeros(0)
        cls = {c: [sum(m["cls"][c][0] for m in ms), sum(m["cls"][c][1] for m in ms)] for c, *_ in CLASSES}
        return {"plots": len(ms), "n_gt": n, "dr": 100 * tp / n, "c": 100 * fp / max(tp + fp, 1), "acc": 100 * (tp - fp) / n,
                "rmse": float(np.sqrt(np.mean(e**2))), "bias": float(np.mean(e)), "mae_med": float(np.median(np.abs(e))),
                "gross": int((np.abs(e) > 5).sum()), "cls": {c: 100 * d / max(k, 1) for c, (k, d) in cls.items()}}  # fmt: skip

    print(f"| {scanner} | plots | trees | dr % | c % | acc % | DBH RMSE cm | bias cm | median abs err cm | err > 5 cm | "
          + " | ".join(f"dr {c} cm" for c, *_ in CLASSES) + " |")
    print("| --- " * (10 + len(CLASSES)) + "|")
    for key, label in (("ours", "this pipeline"), ("paper", "dataset paper")):
        s = pooled(key)
        print(f"| {label} | {s['plots']} | {s['n_gt']} | {s['dr']:.1f} | {s['c']:.1f} | {s['acc']:.1f} | {s['rmse']:.2f} | "
              f"{s['bias']:+.2f} | {s['mae_med']:.2f} | {s['gross']} | " + " | ".join(f"{v:.0f}" for v in s["cls"].values()) + " |")  # fmt: skip


if __name__ == "__main__":
    main()
