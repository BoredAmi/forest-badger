"""Scoring estimated stems against ground truth.

Matching: Hungarian assignment on xy distance between estimated stem centres and ground-truth
centres at breast height, gated at max(gate_m, gate_dbh_frac * DBH_gt). Pairs beyond the gate
do not count as matches.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

DEFAULT_DBH_CLASSES = ((0.0, 0.15), (0.15, 0.30), (0.30, np.inf))


def match_stems(
    gt_xy: np.ndarray,
    gt_dbh: np.ndarray,
    est_xy: np.ndarray,
    gate_m: float = 0.5,
    gate_dbh_frac: float = 0.5,
) -> list[tuple[int, int]]:
    """Return (gt_index, est_index) pairs."""
    if len(gt_xy) == 0 or len(est_xy) == 0:
        return []
    cost = np.linalg.norm(gt_xy[:, None, :] - est_xy[None, :, :], axis=2)
    gate = np.maximum(gate_m, gate_dbh_frac * np.asarray(gt_dbh))[:, None]
    big = 1e6
    rows, cols = linear_sum_assignment(np.where(cost <= gate, cost, big))
    return [(int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] <= gate[r, 0]]


def inventory_metrics(
    gt_xy: np.ndarray,
    gt_dbh: np.ndarray,
    est_xy: np.ndarray,
    est_dbh: np.ndarray,
    gate_m: float = 0.5,
    dbh_classes=DEFAULT_DBH_CLASSES,
) -> dict:
    gt_xy, gt_dbh = np.asarray(gt_xy, float).reshape(-1, 2), np.asarray(gt_dbh, float)
    est_xy, est_dbh = np.asarray(est_xy, float).reshape(-1, 2), np.asarray(est_dbh, float)
    pairs = match_stems(gt_xy, gt_dbh, est_xy, gate_m)
    tp = len(pairs)
    fp = len(est_xy) - tp
    fn = len(gt_xy) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    m: dict = {
        "n_gt": len(gt_xy),
        "n_est": len(est_xy),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }
    if tp:
        gi = np.array([p[0] for p in pairs])
        ei = np.array([p[1] for p in pairs])
        err = est_dbh[ei] - gt_dbh[gi]
        pos = np.linalg.norm(est_xy[ei] - gt_xy[gi], axis=1)
        m.update(
            dbh_rmse_m=float(np.sqrt(np.mean(err**2))),
            dbh_bias_m=float(np.mean(err)),
            dbh_mae_m=float(np.mean(np.abs(err))),
            dbh_rel_rmse_pct=float(100.0 * np.sqrt(np.mean(err**2)) / np.mean(gt_dbh[gi])),
            pos_rmse_m=float(np.sqrt(np.mean(pos**2))),
        )
    matched = np.zeros(len(gt_xy), bool)
    if tp:
        matched[[p[0] for p in pairs]] = True
    m["recall_by_dbh_class"] = {
        f"{lo * 100:.0f}-{'inf' if np.isinf(hi) else f'{hi * 100:.0f}'}cm": (
            float(matched[(gt_dbh >= lo) & (gt_dbh < hi)].mean()) if ((gt_dbh >= lo) & (gt_dbh < hi)).any() else None
        )
        for lo, hi in dbh_classes
    }
    return m


def load_xy_dbh(path: str | Path, x_col: str, y_col: str, dbh_col: str = "dbh") -> tuple[np.ndarray, np.ndarray]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    xy = np.array([[float(r[x_col]), float(r[y_col])] for r in rows]).reshape(-1, 2)
    dbh = np.array([float(r[dbh_col]) for r in rows])
    return xy, dbh


def metrics_markdown(m: dict, title: str = "Inventory") -> str:
    def cm(v):
        return f"{100 * v:.2f} cm" if v is not None else "n/a"

    lines = [
        f"| {title} | value |",
        "|---|---|",
        f"| stems GT / est / matched | {m['n_gt']} / {m['n_est']} / {m['tp']} |",
        f"| precision / recall / F1 | {m['precision']:.3f} / {m['recall']:.3f} / {m['f1']:.3f} |",
        f"| DBH RMSE | {cm(m.get('dbh_rmse_m'))} ({m.get('dbh_rel_rmse_pct', float('nan')):.1f} %) |",
        f"| DBH bias | {cm(m.get('dbh_bias_m'))} |",
        f"| position RMSE | {cm(m.get('pos_rmse_m'))} |",
    ]
    for k, v in m["recall_by_dbh_class"].items():
        lines.append(f"| recall DBH {k} | {'n/a' if v is None else f'{v:.3f}'} |")
    return "\n".join(lines)
