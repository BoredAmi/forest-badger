"""Point cloud -> stem list (position at breast height + DBH)."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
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
    min_inlier_ratio: float = 0.5
    min_arc_deg: float = 90.0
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


def run_inventory(points: np.ndarray, cfg: InventoryConfig | None = None, dtm: Dtm | None = None) -> list[Stem]:
    cfg = cfg or InventoryConfig()
    pts = np.asarray(points, dtype=float)[:, :3]
    dtm = dtm or build_dtm(pts, cfg.dtm_cell)
    hag = pts[:, 2] - dtm.height(pts[:, 0], pts[:, 1])
    sl = pts[(hag >= cfg.slice_low) & (hag <= cfg.slice_high), :2]
    if len(sl) < cfg.min_cluster_points:
        return []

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
        stems.append(Stem(len(stems), fit.cx, fit.cy, 2.0 * fit.r, fit.n_inliers, fit.rmse, fit.inlier_ratio, arc))
    return stems


def save_stems(stems: list[Stem], path: str | Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[fl.name for fl in fields(Stem)])
        w.writeheader()
        for s in stems:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(s).items()})
