"""2D circle fitting for stem cross-sections."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


@dataclass
class CircleFit:
    cx: float
    cy: float
    r: float
    rmse: float
    inlier_ratio: float
    n_inliers: int


def fit_circle_kasa(xy: np.ndarray) -> tuple[float, float, float]:
    """Algebraic (Kåsa) fit. Fast, but biased toward small radii on short arcs; use as an initial guess."""
    x, y = xy[:, 0], xy[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x**2 + y**2)
    (D, E, F), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = -D / 2.0, -E / 2.0
    r2 = cx**2 + cy**2 - F
    return float(cx), float(cy), float(np.sqrt(max(r2, 0.0)))


def fit_circle_geometric(xy: np.ndarray, init: tuple[float, float, float] | None = None) -> tuple[float, float, float]:
    """Geometric least squares on orthogonal distances (Levenberg–Marquardt)."""
    if init is None:
        init = fit_circle_kasa(xy)

    def res(p):
        return np.hypot(xy[:, 0] - p[0], xy[:, 1] - p[1]) - p[2]

    sol = least_squares(res, np.asarray(init, dtype=float), method="lm")
    cx, cy, r = sol.x
    return float(cx), float(cy), float(abs(r))


def _circle_from_3(p: np.ndarray):
    (x1, y1), (x2, y2), (x3, y3) = p
    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-12:
        return None
    s1, s2, s3 = x1**2 + y1**2, x2**2 + y2**2, x3**2 + y3**2
    cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    return cx, cy, float(np.hypot(x1 - cx, y1 - cy))


def fit_circle_ransac(
    xy: np.ndarray,
    inlier_thresh: float = 0.02,
    r_bounds: tuple[float, float] = (0.03, 0.6),
    iterations: int = 300,
    seed: int = 0,
    sample_radius: float = 0.0,
) -> CircleFit | None:
    """RANSAC on 3-point circles, then geometric refinement on the best inlier set.

    sample_radius > 0 draws the 2nd and 3rd points among the neighbours (within sample_radius) of the 1st, so
    that a stem that holds only a small share of a cluttered cluster still gets sampled; 0 samples the whole set.
    """
    n = len(xy)
    if n < 5:
        return None
    rng = np.random.default_rng(seed)
    tree = cKDTree(xy) if sample_radius > 0 else None
    best_inl = None
    for _ in range(iterations):
        if tree is None:
            sample = rng.choice(n, 3, replace=False)
        else:
            i = int(rng.integers(n))
            nb = tree.query_ball_point(xy[i], sample_radius)
            if len(nb) < 3:
                continue
            sample = rng.choice(nb, 3, replace=False)
        c = _circle_from_3(xy[sample])
        if c is None or not (r_bounds[0] <= c[2] <= r_bounds[1]):
            continue
        inl = np.abs(np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1]) - c[2]) < inlier_thresh
        if best_inl is None or inl.sum() > best_inl.sum():
            best_inl = inl
    if best_inl is None or best_inl.sum() < 5:
        return None
    pts = xy[best_inl]
    cx, cy, r = fit_circle_geometric(pts)
    # one re-selection pass with the refined circle
    d = np.abs(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) - r)
    inl = d < inlier_thresh
    if inl.sum() >= 5:
        cx, cy, r = fit_circle_geometric(xy[inl], (cx, cy, r))
        d = np.abs(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) - r)
        inl = d < inlier_thresh
    rmse = float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else float("inf")
    return CircleFit(cx, cy, r, rmse, float(inl.mean()), int(inl.sum()))


def arc_coverage_deg(xy: np.ndarray, cx: float, cy: float, bins: int = 0) -> float:
    """Angular span of points around the centre: 360 minus the largest empty gap.

    bins > 0 instead returns the occupied share of the circumference (360 * occupied bins / bins). A circle
    strung through separate clumps of clutter has a long span but few occupied bins; a stem has both."""
    if len(xy) < 2:
        return 0.0
    if bins > 0:
        b = ((np.arctan2(xy[:, 1] - cy, xy[:, 0] - cx) + np.pi) / (2 * np.pi) * bins).astype(int) % bins
        return 360.0 * len(np.unique(b)) / bins
    a = np.sort(np.arctan2(xy[:, 1] - cy, xy[:, 0] - cx))
    gaps = np.diff(np.concatenate([a, [a[0] + 2.0 * np.pi]]))
    return float(np.degrees(2.0 * np.pi - gaps.max()))
