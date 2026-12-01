"""End-to-end on the geometric scan proxy. Thresholds sit below the measured performance on
purpose: these tests catch regressions; they don't advertise results."""

import numpy as np

from forest_inventory import inventory_metrics, run_inventory
from forestgen import ForestConfig, generate_forest
from forestgen.synthetic_scan import ScanConfig, simulate_scan


def _run(**forest_kw):
    f = generate_forest(ForestConfig(size_x=25, size_y=25, **forest_kw))
    cloud = simulate_scan(f, ScanConfig(seed=0))
    stems = run_inventory(cloud)
    gxy = np.array([[t.x_bh, t.y_bh] for t in f.trees])
    gd = np.array([t.dbh for t in f.trees])
    exy = np.array([[s.x, s.y] for s in stems]).reshape(-1, 2)
    return inventory_metrics(gxy, gd, exy, np.array([s.dbh for s in stems]))


def test_clean_flat_plot():
    m = _run(seed=11, slope_deg=0, terrain_roughness=0, max_lean_deg=0, max_ellipticity=0, shrubs_per_ha=0, logs_per_ha=0)
    assert m["recall"] >= 0.9 and m["precision"] >= 0.95
    assert m["dbh_rmse_m"] < 0.01


def test_default_cluttered_plot():
    m = _run(seed=12)
    assert m["recall"] >= 0.8 and m["precision"] >= 0.9
    assert m["dbh_rmse_m"] < 0.03


def _ring(cx, cy, r, z0, z1, n=400, seed=0):
    rng = np.random.default_rng(seed)
    a, z = rng.uniform(0, 2 * np.pi, n), rng.uniform(z0, z1, n)
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a), z])


def test_stem_verification_rejects_objects_that_stop_below_2m():
    ground = np.column_stack([np.random.default_rng(1).uniform(-5, 5, (4000, 2)), np.zeros(4000)])
    stem = _ring(0.0, 0.0, 0.15, 0.0, 4.0, n=3000)  # continues upward
    leaf = _ring(2.0, 2.0, 0.08, 1.2, 1.4, n=300)  # sphere-like leaf seen only in the slice
    stems = run_inventory(np.vstack([ground, stem, leaf]))
    assert len(stems) == 1 and np.hypot(stems[0].x, stems[0].y) < 0.02 and stems[0].upper_points >= 10
    from forest_inventory import InventoryConfig

    assert len(run_inventory(np.vstack([ground, stem, leaf]), InventoryConfig(verify_min_points=0))) == 2
