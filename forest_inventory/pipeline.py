"""Point cloud -> stem list (position at breast height + DBH)."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields, replace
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
    # Verticality filter for cluttered real clouds (0 = off, the default; the simulated maps do not need it).
    # A stem is locally a vertical surface, so its normal is horizontal; leaves, twigs and shrubs scatter. Slice
    # points whose local normal (PCA over vert_k neighbours in a band around the slice) has |n_z| above
    # 1 - min_verticality are dropped before clustering.
    min_verticality: float = 0.0
    vert_k: int = 16
    vert_band: float = 0.2  # the neighbourhood band extends this far above and below the slice
    # Multi-slice consistency for cluttered real clouds (empty = off, the default). A stem gives a circle with
    # about the same centre and radius in every thin slice; a circle strung through clutter in the breast-height
    # slice does not repeat. Each candidate is refitted in these height bands (m above ground), with the radius
    # bounded to +-consistency_radius_tol of the breast-height radius; a band agrees when its circle passes the
    # rmse and arc gates and its centre lies within max(3 cm, consistency_center_tol * r). At least
    # consistency_min bands must agree.
    consistency_slices: tuple[tuple[float, float], ...] = ()
    consistency_min: int = 2
    consistency_center_tol: float = 0.5
    consistency_radius_tol: float = 0.3
    # RANSAC in cluttered clusters (both off by default). ransac_sample_radius > 0 samples circle triples locally
    # (see fit_circle_ransac). inlier_local_margin > 0 measures the inlier ratio only over points within
    # r + margin of the centre (how clean the stem's own neighbourhood is), not over the whole cluster, which
    # in real clouds also holds branches and shrubs next to the stem.
    ransac_sample_radius: float = 0.0
    ransac_iterations: int = 300
    inlier_local_margin: float = 0.0
    arc_bins: int = 0  # > 0: min_arc_deg applies to the occupied share of the circumference (see arc_coverage_deg)
    # Inlier band from the cloud itself (off by default). True: ransac_thresh, inlier_local_margin and max_rmse
    # become max(their value, estimate_stem_noise(...)), the stem-surface noise measured on this cloud. A SLAM map
    # carries more than the sensor's noise (a stem seen on two passes shows two offset arcs), so a band set from
    # the sensor spec rejects most stems there (Isaac FAST-LIO2 map, local inlier gate 0.7: recall 0.08).
    band_from_cloud: bool = False
    # Resolution floor (0 = off, the default). A blob that is not a ring (a stem thinner than the noise, a twig)
    # blurred by noise sigma fits a circle of radius ~1.25 sigma (the Rayleigh mean) with every point an inlier,
    # so a fitted radius below min_radius_noise_k * band cannot be told from a blob: r_min is raised to it. On the
    # cluttered Isaac FAST-LIO2 map (band 2.9 cm) 42 of the 64 false positives were 1-4 cm saplings fitted as
    # 6-9 cm stems.
    min_radius_noise_k: float = 0.0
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
    consistent_slices: int = -1  # height bands whose circle agrees (-1: check disabled)


def run_inventory(points: np.ndarray, cfg: InventoryConfig | None = None, dtm: Dtm | None = None) -> list[Stem]:
    cfg = cfg or InventoryConfig()
    pts = np.asarray(points, dtype=float)[:, :3]
    dtm = dtm or build_dtm(pts, cfg.dtm_cell)
    hag = pts[:, 2] - dtm.height(pts[:, 0], pts[:, 1])
    if cfg.band_from_cloud:
        band = estimate_stem_noise(pts, dtm, hag=hag)
        if np.isfinite(band):
            cfg = replace(cfg, band_from_cloud=False, ransac_thresh=max(cfg.ransac_thresh, band),
                          inlier_local_margin=max(cfg.inlier_local_margin, band) if cfg.inlier_local_margin > 0 else 0.0,
                          max_rmse=max(cfg.max_rmse, band))  # fmt: skip
    if cfg.min_radius_noise_k > 0:
        cfg = replace(cfg, r_min=max(cfg.r_min, cfg.min_radius_noise_k * cfg.ransac_thresh))
    in_slice = (hag >= cfg.slice_low) & (hag <= cfg.slice_high)
    if cfg.min_verticality > 0 and in_slice.sum() > cfg.vert_k:
        band = pts[(hag >= cfg.slice_low - cfg.vert_band) & (hag <= cfg.slice_high + cfg.vert_band)]
        v = verticality(pts[in_slice], band, cfg.vert_k)
        idx = np.flatnonzero(in_slice)
        in_slice[idx[v < cfg.min_verticality]] = False
    sl = pts[in_slice, :2]
    if len(sl) < cfg.min_cluster_points:
        return []
    upper = None
    if cfg.verify_min_points > 0:
        up = pts[(hag >= cfg.verify_low) & (hag <= cfg.verify_high), :2]
        upper = (cKDTree(up), up) if len(up) else None

    bands = []
    for lo, hi in cfg.consistency_slices:
        b = pts[(hag >= lo) & (hag <= hi), :2]
        bands.append((cKDTree(b), b) if len(b) else None)

    labels = DBSCAN(eps=cfg.cluster_eps, min_samples=cfg.cluster_min_samples).fit_predict(sl)
    stems: list[Stem] = []
    for lab in np.unique(labels):
        if lab < 0:
            continue
        xy = sl[labels == lab]
        if len(xy) < cfg.min_cluster_points:
            continue
        fit = fit_circle_ransac(xy, cfg.ransac_thresh, (cfg.r_min, cfg.r_max), cfg.ransac_iterations, cfg.seed + int(lab),
                                cfg.ransac_sample_radius)  # fmt: skip
        if fit is None:
            continue
        dist = np.hypot(xy[:, 0] - fit.cx, xy[:, 1] - fit.cy)
        inl = np.abs(dist - fit.r) < cfg.ransac_thresh
        arc = arc_coverage_deg(xy[inl], fit.cx, fit.cy, cfg.arc_bins)
        if cfg.inlier_local_margin > 0:
            fit.inlier_ratio = float(inl.sum() / max(np.sum(dist <= fit.r + cfg.inlier_local_margin), 1))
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
        n_cons = -1
        if bands:
            n_cons = sum(_agrees(b, fit.cx, fit.cy, fit.r, cfg, int(lab)) for b in bands)
            if n_cons < cfg.consistency_min:
                continue
        stems.append(Stem(len(stems), fit.cx, fit.cy, 2.0 * fit.r, fit.n_inliers, fit.rmse, fit.inlier_ratio, arc, n_up, n_cons))
    return stems


def estimate_stem_noise(points: np.ndarray, dtm: Dtm | None = None, min_dbh: float = 0.2, hag=None) -> float:
    """Robust sigma (1.4826 MAD) of breast-height slice residuals around large stems (DBH >= min_dbh) found with
    the default configuration; nan if there are fewer than 3 such stems. LAUT plots 1-4: PLS 3.0 cm (ZEB Horizon
    spec +-3 cm), TLS 0.9 cm; Isaac XT32: ground-truth-pose map 1.6 cm, FAST-LIO2 map 2.9-3.2 cm."""
    pts = np.asarray(points, dtype=float)[:, :3]
    cfg = InventoryConfig()
    dtm = dtm or build_dtm(pts, cfg.dtm_cell)
    if hag is None:
        hag = pts[:, 2] - dtm.height(pts[:, 0], pts[:, 1])
    big = [s for s in run_inventory(pts, cfg, dtm=dtm) if s.dbh >= min_dbh]
    if len(big) < 3:
        return float("nan")
    sl = pts[(hag >= cfg.slice_low) & (hag <= cfg.slice_high), :2]
    tree = cKDTree(sl)
    res = []
    for st in big:
        idx = tree.query_ball_point([st.x, st.y], st.dbh / 2 + 0.15)
        d = np.hypot(sl[idx, 0] - st.x, sl[idx, 1] - st.y) - st.dbh / 2
        res.append(d[np.abs(d) < 0.15])
    r = np.concatenate(res)
    return float(1.4826 * np.median(np.abs(r - np.median(r))))


def _agrees(band, cx: float, cy: float, r: float, cfg: InventoryConfig, seed: int) -> bool:
    if band is None:
        return False
    tree, xy = band
    tol = max(0.03, cfg.consistency_center_tol * r)
    idx = tree.query_ball_point([cx, cy], r * (1 + cfg.consistency_radius_tol) + tol + cfg.ransac_thresh)
    if len(idx) < cfg.min_cluster_points:
        return False
    p = xy[idx]
    rb = (max(r * (1 - cfg.consistency_radius_tol), 0.005), r * (1 + cfg.consistency_radius_tol))
    f = fit_circle_ransac(p, cfg.ransac_thresh, rb, cfg.ransac_iterations, cfg.seed + seed, cfg.ransac_sample_radius)
    if f is None or f.rmse > cfg.max_rmse or np.hypot(f.cx - cx, f.cy - cy) > tol:
        return False
    inl = np.abs(np.hypot(p[:, 0] - f.cx, p[:, 1] - f.cy) - f.r) < cfg.ransac_thresh
    return arc_coverage_deg(p[inl], f.cx, f.cy, cfg.arc_bins) >= cfg.min_arc_deg


def verticality(query: np.ndarray, cloud: np.ndarray, k: int = 16) -> np.ndarray:
    """1 - |n_z| of the local surface normal (smallest PCA axis of the k nearest cloud points) at each query point.
    1 for a vertical surface such as a stem, 0 for a horizontal one."""
    k = min(k, len(cloud))
    _, nn = cKDTree(cloud).query(query, k=k)
    nb = cloud[nn]  # (n, k, 3)
    nb = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb) / k
    _, vec = np.linalg.eigh(cov)  # ascending eigenvalues; column 0 is the normal
    return 1.0 - np.abs(vec[:, 2, 0])


def save_stems(stems: list[Stem], path: str | Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[fl.name for fl in fields(Stem)])
        w.writeheader()
        for s in stems:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(s).items()})
