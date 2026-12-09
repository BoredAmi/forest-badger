"""README figures from experiment JSON (static PNG, light surface). Run in the project venv.

    python eval/make_figures.py pose-sensitivity experiments/results/m3/pose_sensitivity_s1_d300.json docs/figures/pose_sensitivity.png
    python eval/make_figures.py m2 experiments/results/m2/summary.json docs/figures/
    python eval/make_figures.py m4 experiments/results/m4 docs/figures/

Palette: validated categorical slots 1-3 (blue, orange, aqua); text in neutral inks, never series colour;
one y-scale per panel (separate panels instead of dual axes).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titlecolor": INK, "axes.titleweight": "bold",
})  # fmt: skip


def _line(ax, x, y, color=SERIES[0], weak=None):
    """2 px line with 7 pt markers; points flagged `weak` are drawn hollow."""
    ax.plot(x, y, color=color, linewidth=2, zorder=2)
    weak = np.zeros(len(x), bool) if weak is None else np.asarray(weak)
    x, y = np.asarray(x, float), np.asarray(y, float)
    ax.scatter(x[~weak], y[~weak], s=55, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.scatter(x[weak], y[weak], s=55, facecolor=SURFACE, edgecolor=color, linewidth=2, zorder=3)


def pose_sensitivity(src: Path, out: Path) -> None:
    d = json.loads(src.read_text())
    res = d["results"]
    pos = sorted((r for r in res if r["kind"] == "position"), key=lambda r: r["level"])
    yaw = sorted((r for r in res if r["kind"] == "yaw"), key=lambda r: r["level"])
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharey="row", sharex="col")
    for col, (rows, xs, xlabel) in enumerate([
        (pos, [r["level"] * 100 for r in pos], "position error added (RMS, cm)"),
        (yaw, [r["level"] for r in yaw], "heading error added (RMS, deg)"),
    ]):  # fmt: skip
        rec = [r["recall"] for r in rows]
        dbh = [np.nan if r["dbh_rmse_m"] is None else r["dbh_rmse_m"] * 100 for r in rows]
        ax = axes[0, col]
        _line(ax, xs, rec)
        ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel("stem recall" if col == 0 else "")
        ax = axes[1, col]
        _line(ax, xs, dbh, weak=[r < 0.5 for r in rec])
        ax.set_ylabel("DBH RMSE (cm)" if col == 0 else "")
        ax.set_xlabel(xlabel)
        if col == 1:
            for a in axes[:, col]:
                a.set_xscale("log")
        else:
            for a in axes[:, col]:
                a.set_xscale("symlog", linthresh=1)
        for a in axes[:, col]:
            a.set_xticks(xs)
            a.set_xticklabels([f"{x:g}" for x in xs])
    axes[0, 0].set_title("Smooth position drift")
    axes[0, 1].set_title("Heading drift")
    n = res[0]["n_gt"]
    fig.suptitle("How accurate must odometry be for DBH?", x=0.02, y=0.985, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.02, 0.925, f"Ground-truth LiDAR poses plus controlled errors, same recorded scans; {n} stems within 8 m of the path.\n"
             "DBH RMSE is over detected stems; hollow points: under half the stems detected (RMSE covers only survivors).",
             fontsize=9, color=INK2, va="top")  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"[figures] {out}")


def m2(summary: Path, outdir: Path) -> None:
    rows = [r for r in json.loads(summary.read_text()) if re.fullmatch(r"s\d+_d\d+", r["run"])]
    methods = [("fast_lio", "FAST-LIO2"), ("kiss_icp_nodeskew", "KISS-ICP\n(no deskew)"), ("kiss_icp", "KISS-ICP\n(deskew)")]
    maps = [("gt", "ground truth"), ("fast_lio", "FAST-LIO2"), ("kiss_icp_nodeskew", "KISS-ICP\n(no deskew)"), ("kiss_icp", "KISS-ICP\n(deskew)")]
    rng = np.random.default_rng(0)

    # odometry: end drift and heading error per run, one dot per run (dot colour = plot density)
    dens = sorted({int(r["run"].split("_d")[1]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, key, label in ((axes[0], "end_drift_pct", "end drift (% of path)"), (axes[1], "end_yaw_err_deg", "|end heading error| (deg)")):
        for i, (m, _) in enumerate(methods):
            for j, d in enumerate(dens):
                v = [abs(r[m][key]) for r in rows if r[m] and r["run"].endswith(f"_d{d}")]
                ax.scatter(i + (j - 0.5) * 0.18 + rng.uniform(-0.03, 0.03, len(v)), v, s=46, color=SERIES[j],
                           edgecolor=SURFACE, linewidth=1.5, zorder=3, label=f"{d} stems/ha" if i == 0 else None)  # fmt: skip
        ax.set_yscale("log")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([m[1] for m in methods])
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Odometry on the gaited carrier (3 seeds per density, ~300 m lawnmower paths)", x=0.02, ha="left",
                 fontsize=12, fontweight="bold", color=INK)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "m2_odometry.png", dpi=160)
    print(f"[figures] {outdir / 'm2_odometry.png'}")

    # inventory: recall and DBH RMSE per map source
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, key, label, scale in ((axes[0], "recall", "stem recall (<= 8 m of path)", 1.0), (axes[1], "dbh_rmse_m", "DBH RMSE (cm)", 100.0)):
        for i, (m, _) in enumerate(maps):
            for j, d in enumerate(dens):
                v = [r[f"inv_{m}"]["reachable"].get(key) for r in rows if r.get(f"inv_{m}") and r["run"].endswith(f"_d{d}")]
                v = [x * scale for x in v if x is not None]
                ax.scatter(i + (j - 0.5) * 0.18 + rng.uniform(-0.03, 0.03, len(v)), v, s=46, color=SERIES[j],
                           edgecolor=SURFACE, linewidth=1.5, zorder=3, label=f"{d} stems/ha" if i == 0 else None)  # fmt: skip
        ax.set_xticks(range(len(maps)))
        ax.set_xticklabels([m[1] for m in maps])
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Inventory on maps built from each pose source (same scans)", x=0.02, ha="left", fontsize=12,
                 fontweight="bold", color=INK)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(outdir / "m3_inventory.png", dpi=160)
    print(f"[figures] {outdir / 'm3_inventory.png'}")
    heading_vs_recall(summary, outdir)
    carrier_vs_policy(summary, outdir)


def carrier_vs_policy(summary: Path, outdir: Path) -> None:
    """Same plot, kinematic carrier vs walking policy: FAST-LIO2 ATE and the recall of its map (all stems)."""
    by = {r["run"]: r for r in json.loads(summary.read_text())}
    plots = sorted((n[: -len("_policy")] for n in by if n.endswith("_policy") and n[: -len("_policy")] in by and by[n].get("inv_fast_lio")),
                   key=lambda n: (int(n.split("_d")[1]), n))  # fmt: skip
    if not plots:
        return
    # the trotting policy replaced the three-legged first policy (both with FAST-LIO2 started once standing)
    trot = "_policy_gait_shrub" if any(p + "_policy_gait_shrub" in by for p in plots) else "_policy_gait"  # final planner if run
    variants = [("", "kinematic carrier"), ("_policy_init1s", "first policy (three-legged)"), (trot, "trotting policy")]
    if not any(p + trot in by for p in plots):
        variants = [("", "kinematic carrier"), ("_policy", "walking policy")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    x = np.arange(len(plots))
    panels = ((axes[0], lambda r: 100 * r["fast_lio"]["ate_rmse_m"], "FAST-LIO2 ATE RMSE (cm, log scale)"),
              (axes[1], lambda r: r["inv_fast_lio"]["all"]["recall"], "stem recall on the FAST-LIO2 map"))  # fmt: skip
    for ax, get, label in panels:
        for i, (suffix, name) in enumerate(variants):
            v = np.array([get(by[p + suffix]) if by.get(p + suffix, {}).get("inv_fast_lio") else np.nan for p in plots])
            ax.scatter(x + (i - (len(variants) - 1) / 2) * 0.22, v, s=60, color=SERIES[i], edgecolor=SURFACE, linewidth=1.5,
                       zorder=3, label=name)  # fmt: skip
        ax.set_xticks(x)
        ax.set_xticklabels([p.replace("_d", "\n") + "/ha" for p in plots], fontsize=9)
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
    axes[0].set_yscale("log")
    axes[0].set_yticks([2, 5, 10, 20, 50])
    axes[0].set_yticklabels(["2", "5", "10", "20", "50"])
    axes[0].set_ylim(2, 70)
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].legend(frameon=False, fontsize=9, loc="lower left")
    title = ("Trotting policy: carrier-level ATE and recall (carrier FAST-LIO2 failed on s2/800)" if len(variants) == 3 else
             "Real gait: same FAST-LIO2 ATE, about 11 points less recall (carrier FAST-LIO2 failed on s2/800)")  # fmt: skip
    fig.suptitle(title,
                 x=0.02, ha="left", fontsize=12, fontweight="bold", color=INK)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(outdir / "carrier_vs_policy.png", dpi=160)
    print(f"[figures] {outdir / 'carrier_vs_policy.png'}")


def heading_vs_recall(summary: Path, outdir: Path) -> None:
    """End heading error of each odometry run against stem recall of the map built from its poses (carrier runs)."""
    rows = json.loads(summary.read_text())
    methods = [("fast_lio", "FAST-LIO2", "o"), ("kiss_icp_nodeskew", "KISS-ICP (no deskew)", "s"), ("kiss_icp", "KISS-ICP (deskew)", "^")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.axvline(0.1, color=INK2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(0.105, 0.78, "0.1° RMS heading error\nhalves recall\n(pose-sensitivity study)", color=INK2, fontsize=9, va="center")
    for i, (m, label, marker) in enumerate(methods):
        pts = [(max(abs(r[m]["end_yaw_err_deg"]), 3e-3), r[f"inv_{m}"]["reachable"]["recall"])
               for r in rows if r.get(m) and r.get(f"inv_{m}") and r["run"] != "pilot" and "policy" not in r["run"]]  # fmt: skip
        x, y = np.array(pts).T
        ax.scatter(x, y, s=60, marker=marker, color=SERIES[i], edgecolor=SURFACE, linewidth=1.5, zorder=3, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("|end heading error| of the odometry run (deg, log scale)")
    ax.set_ylabel("stem recall on its map (<= 8 m of path)")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("Only runs that keep heading within about 0.1° give usable maps", loc="left")
    fig.tight_layout()
    fig.savefig(outdir / "heading_vs_recall.png", dpi=160)
    print(f"[figures] {outdir / 'heading_vs_recall.png'}")


def m4(resdir: Path, outdir: Path) -> None:
    """LAUT real scans: detection rate by DBH class, this pipeline vs the dataset paper (all plots, DBH >= 5 cm)."""

    def classes(path: Path, key: str):
        plots = json.loads(path.read_text())["plots"].values()
        names = list(next(iter(plots))[key]["cls"])
        n = np.array([sum(p[key]["cls"][c][0] for p in plots) for c in names])
        d = np.array([sum(p[key]["cls"][c][1] for p in plots) for c in names])
        return names, 100 * d / np.maximum(n, 1), n

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, sc in zip(axes, ("PLS", "TLS")):
        series = [(resdir / f"laut_{sc.lower()}.json", "paper", "dataset paper (Gollob et al.)", SERIES[0]),
                  (resdir / f"laut_{sc.lower()}.json", "ours", "this pipeline, real-data options", SERIES[1]),
                  (resdir / f"laut_{sc.lower()}_simcfg.json", "ours", "this pipeline, simulation defaults", SERIES[2])]  # fmt: skip
        series = [x for x in series if x[0].exists()]
        w = 0.8 / len(series)
        for i, (f, key, label, col) in enumerate(series):
            names, dr, n = classes(f, key)
            x = np.arange(len(names)) + (i - (len(series) - 1) / 2) * w
            ax.bar(x, dr, width=w - 0.03, color=col, label=label, zorder=2)
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels([f"{c} cm\n(n={k})" for c, k in zip(names, n)], fontsize=9)
        ax.set_title(f"{sc}: {'handheld SLAM, 20 plots' if sc == 'PLS' else 'static scanner, 17 plots'}", loc="left")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("trees detected (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, ncol=3, loc="upper left", bbox_to_anchor=(0.02, 0.92))
    fig.suptitle("Real scans (LAUT): large stems are found, small stems in clutter are the gap", x=0.02, ha="left",
                 fontsize=12, fontweight="bold", color=INK)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(outdir / "laut_detection_by_dbh.png", dpi=160)
    print(f"[figures] {outdir / 'laut_detection_by_dbh.png'}")


if __name__ == "__main__":
    cmd, src, out = sys.argv[1:4]
    {"pose-sensitivity": pose_sensitivity, "m2": m2, "m4": m4}[cmd](Path(src), Path(out))
