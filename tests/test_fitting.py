import numpy as np
import pytest

from forest_inventory.fitting import arc_coverage_deg, fit_circle_geometric, fit_circle_kasa, fit_circle_ransac


def circle_pts(cx, cy, r, arc_deg=360.0, n=200, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, np.deg2rad(arc_deg), n)
    xy = np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])
    return xy + rng.normal(0, noise, xy.shape)


@pytest.mark.parametrize("arc", [360.0, 180.0, 120.0])
def test_noise_free_fit_under_5mm(arc):
    xy = circle_pts(3.0, -2.0, 0.17, arc)
    for cx, cy, r in (fit_circle_kasa(xy), fit_circle_geometric(xy)):
        assert abs(2 * r - 0.34) < 0.005
        assert np.hypot(cx - 3.0, cy + 2.0) < 0.005
    fit = fit_circle_ransac(xy)
    assert fit is not None and abs(2 * fit.r - 0.34) < 0.005


def test_ransac_rejects_outliers():
    rng = np.random.default_rng(1)
    xy = np.vstack([circle_pts(0, 0, 0.2, 200, noise=0.005), rng.uniform(-0.6, 0.6, (60, 2))])
    fit = fit_circle_ransac(xy)
    assert fit is not None
    assert abs(fit.r - 0.2) < 0.01
    assert fit.inlier_ratio < 0.9


def test_arc_coverage():
    xy = circle_pts(0, 0, 1, 90, n=500)
    assert 85 < arc_coverage_deg(xy, 0, 0) <= 90


def test_arc_bins_see_gaps_between_clumps():
    # three tight clumps spread round a circle: a long span, but little of the circumference is hit
    xy = np.vstack([circle_pts(0, 0, 0.4, 8, n=60, seed=s) @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).T
                    for s, t in enumerate(np.deg2rad([0, 120, 240]))])  # fmt: skip
    assert arc_coverage_deg(xy, 0, 0) > 200
    assert arc_coverage_deg(xy, 0, 0, bins=36) <= 60
    ring = circle_pts(0, 0, 0.4, 360, n=500)
    assert arc_coverage_deg(ring, 0, 0, bins=36) == 360


def test_local_sampling_finds_a_stem_that_is_a_small_share_of_the_cluster():
    rng = np.random.default_rng(5)
    stem = circle_pts(0, 0, 0.08, 360, n=150, noise=0.003)
    clutter = rng.uniform(-1.5, 1.5, (1350, 2))  # 90 % of the points
    xy = np.vstack([stem, clutter])
    fit = fit_circle_ransac(xy, 0.01, (0.025, 0.6), iterations=300, seed=0, sample_radius=0.3)
    assert fit is not None and abs(fit.r - 0.08) < 0.01 and np.hypot(fit.cx, fit.cy) < 0.02
