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
