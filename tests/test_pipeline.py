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


def test_verticality_separates_stem_surface_from_clutter():
    from forest_inventory.pipeline import verticality

    stem = _ring(0, 0, 0.15, 1.0, 1.6, n=3000)
    rng = np.random.default_rng(3)
    plate = np.column_stack([rng.uniform(2, 3, (3000, 2)), np.full(3000, 1.3) + rng.normal(0, 0.002, 3000)])
    cloud = np.vstack([stem, plate])
    v = verticality(cloud, cloud, k=16)
    assert np.median(v[: len(stem)]) > 0.9
    assert np.median(v[len(stem) :]) < 0.1


def test_verticality_filter_keeps_stems_and_drops_a_shrub():
    rng = np.random.default_rng(4)
    ground = np.column_stack([rng.uniform(-5, 5, (6000, 2)), np.zeros(6000)])
    stem = _ring(0, 0, 0.12, 0.0, 3.5, n=6000)
    leaves = []  # a shrub: 400 leaves, 4 cm discs with random orientation, in a 1.2 m wide crown from 0.8 to 3.2 m
    for c in np.column_stack([rng.normal(2.5, 0.3, (400, 2)), rng.uniform(0.8, 3.2, 400)]):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        w = np.cross(n, u)
        a, r = rng.uniform(0, 2 * np.pi, 25), 0.02 * np.sqrt(rng.uniform(0, 1, 25))
        leaves.append(c + (r * np.cos(a))[:, None] * u + (r * np.sin(a))[:, None] * w)
    shrub = np.vstack(leaves)
    cloud = np.vstack([ground, stem, shrub])
    from dataclasses import replace

    from forest_inventory import InventoryConfig

    stems = run_inventory(cloud, replace(InventoryConfig(), min_verticality=0.8))
    assert len(stems) == 1 and abs(stems[0].dbh - 0.24) < 0.01
    assert len(run_inventory(cloud)) > 1  # without the filter the shrub passes as a stem


def test_voxel_downsample_keeps_original_points():
    from forest_inventory.io import voxel_downsample

    p = np.array([[0.001, 0.0, 0.0], [0.004, 0.002, 0.0], [0.05, 0.0, 0.0]])
    out = voxel_downsample(p, 0.01)
    assert len(out) == 2 and np.allclose(out[0], p[0])


def test_consistency_rejects_a_circle_that_does_not_recur_with_height():
    from dataclasses import replace

    from forest_inventory import InventoryConfig

    rng = np.random.default_rng(6)
    ground = np.column_stack([rng.uniform(-5, 5, (6000, 2)), np.zeros(6000)])
    stem = _ring(0, 0, 0.12, 0.0, 3.5, n=6000)
    # a ring only in the breast-height slice plus scattered points above it (passes the 2-3 m point-count check)
    fake = np.vstack([_ring(3, 0, 0.2, 1.22, 1.38, n=600), np.column_stack([rng.normal([3, 0], 0.3, (800, 2)), rng.uniform(0.5, 3.2, 800)])])
    cloud = np.vstack([ground, stem, fake])
    bands = ((0.8, 1.0), (1.0, 1.2), (1.4, 1.6), (1.6, 1.8), (1.8, 2.0))
    cfg = replace(InventoryConfig(), consistency_slices=bands, consistency_min=3)
    assert len(run_inventory(cloud, replace(cfg, consistency_slices=()))) == 2
    stems = run_inventory(cloud, cfg)
    assert len(stems) == 1 and abs(stems[0].x) < 0.02 and stems[0].consistent_slices >= 3


def test_stem_noise_estimate_tracks_scan_noise_and_widens_the_band():
    from dataclasses import replace

    from forest_inventory import InventoryConfig, estimate_stem_noise

    f = generate_forest(ForestConfig(seed=2, density_per_ha=300))
    sig = {}
    for noise in (0.005, 0.03):
        cloud = simulate_scan(f, ScanConfig(seed=2, range_noise=noise))
        sig[noise] = estimate_stem_noise(cloud)
    assert sig[0.03] > 2 * sig[0.005]
    assert 0.02 < sig[0.03] < 0.045  # isotropic 3D noise projects to ~3 cm radial
    # a band left at 2 cm under 3 cm noise with a strict local inlier gate loses stems; the measured band does not
    gxy = np.array([[t.x_bh, t.y_bh] for t in f.trees])
    gd = np.array([t.dbh for t in f.trees])
    strict = replace(InventoryConfig(), inlier_local_margin=0.02, min_inlier_ratio=0.7)
    rec = {}
    for auto in (False, True):
        st = run_inventory(cloud, replace(strict, band_from_cloud=auto))
        rec[auto] = inventory_metrics(gxy, gd, np.array([[s.x, s.y] for s in st]).reshape(-1, 2), np.array([s.dbh for s in st]))["recall"]
    assert rec[True] > rec[False] + 0.1


def test_resolution_floor_drops_a_noise_blob_but_keeps_a_resolved_stem():
    from forest_inventory import InventoryConfig

    rng = np.random.default_rng(0)
    z = rng.uniform(0.0, 3.0, 4000)
    ground = np.c_[rng.uniform(-3, 3, (3000, 2)), np.zeros(3000)]
    blob = np.c_[rng.normal([0.0, 0.0], 0.03, (2000, 2)), z[:2000]]  # a twig-thin stem under 3 cm noise
    th = rng.uniform(0, 2 * np.pi, 2000)
    ring = np.c_[2.0 + 0.15 * np.cos(th), 0.15 * np.sin(th), z[2000:]]  # DBH 30 cm
    ring[:, :2] += rng.normal(0, 0.03, (2000, 2))
    pts = np.r_[ground, blob, ring]
    cfg = InventoryConfig(ransac_thresh=0.03, max_rmse=0.03, r_min=0.02)
    dbh = sorted(s.dbh for s in run_inventory(pts, cfg))
    assert len(dbh) == 2 and dbh[0] < 0.10  # the blob passes as a ~7 cm stem
    from dataclasses import replace

    dbh = [s.dbh for s in run_inventory(pts, replace(cfg, min_radius_noise_k=1.5))]
    assert len(dbh) == 1 and abs(dbh[0] - 0.30) < 0.03
