"""Point cloud -> stem list (position at breast height + DBH)."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from .fitting import arc_coverage_deg, fit_circle_ransac
from .ground import Dtm, build_dtm


@dataclass
class InventoryConfig:
    dtm_cell: float = 1.0
    slice_low: float = 1.2
    slice_high: float = 1.4
    cluster_eps: float = 0.15
    cluster_min_samples: int = 5
    min_cluster_points: int = 15
    ransac_thresh: float = 0.02
    r_min: float = 0.03
    r_max: float = 0.6
    max_rmse: float = 0.025
    # 0.4, not 0.5: on SLAM maps a stem seen from two passes shows as two slightly offset arcs; RANSAC keeps the
    # dominant one. Tuned on M2 seed 1 only (FAST-LIO2 map recall 0.55 -> 0.95; ground-truth map unchanged).
    min_inlier_ratio: float = 0.4
    min_arc_deg: float = 90.0
    # Stem verification: a real stem continues above the breast-height slice; undergrowth (<= ~1.8 m) and
    # isolated objects do not. Require points on a shell around the fitted circle in a higher band.
    # verify_min_points = 0 disables the check.
    verify_low: float = 2.0
    verify_high: float = 3.0
    verify_margin: float = 0.25  # shell half-width around the circle; covers lean (<=6 deg over 1.2 m) and taper
    verify_min_points: int = 10
    seed: int = 0


@dataclass
class Stem:
    stem_id: int
    x: float
    y: float
    dbh: float
    n_points: int
    rmse: float
    inlier_ratio: float
    arc_deg: float
    upper_points: int = -1  # points found in the verification band (-1: check disabled)


def run_inventory(points: np.ndarray, cfg: InventoryConfig | None = None, dtm: Dtm | None = None) -> list[Stem]:
    cfg = cfg or InventoryConfig()
    pts = np.asarray(points, dtype=float)[:, :3]
    dtm = dtm or build_dtm(pts, cfg.dtm_cell)
    hag = pts[:, 2] - dtm.height(pts[:, 0], pts[:, 1])
    sl = pts[(hag >= cfg.slice_low) & (hag <= cfg.slice_high), :2]
    if len(sl) < cfg.min_cluster_points:
        return []
    upper = None
    if cfg.verify_min_points > 0:
        up = pts[(hag >= cfg.verify_low) & (hag <= cfg.verify_high), :2]
        upper = (cKDTree(up), up) if len(up) else None

    labels = DBSCAN(eps=cfg.cluster_eps, min_samples=cfg.cluster_min_samples).fit_predict(sl)
    stems: list[Stem] = []
    for lab in np.unique(labels):
        if lab < 0:
            continue
        xy = sl[labels == lab]
        if len(xy) < cfg.min_cluster_points:
            continue
        fit = fit_circle_ransac(xy, cfg.ransac_thresh, (cfg.r_min, cfg.r_max), seed=cfg.seed + int(lab))
        if fit is None:
            continue
        inl = np.abs(np.hypot(xy[:, 0] - fit.cx, xy[:, 1] - fit.cy) - fit.r) < cfg.ransac_thresh
        arc = arc_coverage_deg(xy[inl], fit.cx, fit.cy)
        if (
            fit.rmse > cfg.max_rmse
            or fit.inlier_ratio < cfg.min_inlier_ratio
            or arc < cfg.min_arc_deg
            or not (cfg.r_min <= fit.r <= cfg.r_max)
        ):
            continue
        n_up = -1
        if cfg.verify_min_points > 0:
            n_up = 0
            if upper is not None:
                tree, up = upper
                idx = tree.query_ball_point([fit.cx, fit.cy], fit.r + cfg.verify_margin)
                if idx:
                    d = np.hypot(up[idx, 0] - fit.cx, up[idx, 1] - fit.cy)
                    n_up = int(np.sum(d >= max(fit.r - cfg.verify_margin, 0.0)))
            if n_up < cfg.verify_min_points:
                continue
        stems.append(Stem(len(stems), fit.cx, fit.cy, 2.0 * fit.r, fit.n_inliers, fit.rmse, fit.inlier_ratio, arc, n_up))
    return stems


def save_stems(stems: list[Stem], path: str | Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[fl.name for fl in fields(Stem)])
        w.writeheader()
        for s in stems:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(s).items()})
