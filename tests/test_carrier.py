import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from forestgen import ForestConfig, generate_forest
from forestgen.generator import stem_semi_axes
from hb_sim.carrier import G, ImuNoise, PathConfig, build_trajectory, plan_path


@pytest.fixture(scope="module")
def forest():
    return generate_forest(ForestConfig(seed=3, size_x=30, size_y=30, density_per_ha=600))


@pytest.fixture(scope="module")
def traj(forest):
    return build_trajectory(forest, plan_path(forest, PathConfig(lane_spacing=8.0)), speed=0.6)


def test_path_keeps_clear_of_stems_and_logs(forest, traj):
    """Tolerance 0.25 m covers grid discretisation and path smoothing (the smoothed path can cut corners)."""
    cfg = PathConfig()
    xy = traj.pos[:, :2]
    for t in forest.trees:
        a, _ = stem_semi_axes(t, 0.0)
        assert np.min(np.hypot(xy[:, 0] - t.x, xy[:, 1] - t.y)) - a > cfg.stem_clearance - 0.25
    for lg in forest.logs:
        d = 0.5 * lg.length * np.array([np.cos(np.deg2rad(lg.yaw_deg)), np.sin(np.deg2rad(lg.yaw_deg))])
        a, b = np.array([lg.x, lg.y]) - d, np.array([lg.x, lg.y]) + d
        s = np.clip((xy - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        assert np.min(np.linalg.norm(a + s[:, None] * (b - a) - xy, axis=1)) > lg.diameter / 2 + cfg.log_clearance - 0.25


def test_coverage_and_speed(forest, traj):
    assert traj.length_m > 60
    speed = np.linalg.norm(traj.vel_w[:, :2], axis=1)
    assert speed.max() < 0.75 and np.median(speed[speed > 0.1]) > 0.5
    assert np.all(np.isfinite(traj.pos)) and np.allclose(np.linalg.norm(traj.quat_wxyz, axis=1), 1.0)


def test_turn_rate_is_bounded(traj):
    """Curvature-limited speed: path yaw rate <= 0.6 rad/s; the gait adds at most 2*pi*1.8 Hz * 0.8 deg."""
    gait_peak = 2 * np.pi * 1.8 * np.deg2rad(0.8)
    assert np.abs(traj.angvel_w[:, 2]).max() < 0.6 + gait_peak + 0.05


def test_standing_imu_reads_gravity(traj):
    # the 2 s settle phase is exactly static at first; near its end, temporal smoothing of the position
    # (sigma 0.15 s) leaks the start of motion in at a level far below gyro noise
    still = traj.t < 0.5
    f = traj.specific_force_b()[still]
    assert np.allclose(np.linalg.norm(f, axis=1), G, atol=1e-3)
    assert np.abs(traj.angvel_b[still]).max() < 1e-6


def test_noise_free_strapdown_recovers_trajectory(traj):
    """Integrate the derived IMU from the true initial state: catches gravity sign, frame and ordering bugs."""
    rate = traj.rate
    n = int(20 * rate)
    f, w = traj.specific_force_b()[:n], traj.angvel_b[:n]
    R = Rot.from_quat(traj.quat_wxyz[0, [1, 2, 3, 0]])
    p, v = traj.pos[0].copy(), traj.vel_w[0].copy()
    for k in range(n - 1):
        R_next = R * Rot.from_rotvec(0.5 * (w[k] + w[k + 1]) / rate)
        a = 0.5 * (R.apply(f[k]) + R_next.apply(f[k + 1])) - np.array([0, 0, G])
        p = p + v / rate + 0.5 * a / rate**2
        v = v + a / rate
        R = R_next
    R_true = Rot.from_quat(traj.quat_wxyz[n - 1, [1, 2, 3, 0]])
    assert np.degrees((R.inv() * R_true).magnitude()) < 0.2
    assert np.linalg.norm(p - traj.pos[n - 1]) < 0.05


def test_imu_noise_matches_datasheet_densities(traj):
    rate = traj.rate
    nm = ImuNoise(seed=1, gyro_b0=0.0, acc_b0=0.0, gyro_rw=0.0, acc_rw=0.0)
    g, a = nm.apply(np.zeros((200000, 3)), np.zeros((200000, 3)), rate)
    assert np.std(g) == pytest.approx(nm.gyro_nd * np.sqrt(rate), rel=0.02)
    assert np.std(a) == pytest.approx(nm.acc_nd * np.sqrt(rate), rel=0.02)


def test_path_keeps_clear_of_saplings_and_low_crowns():
    from forestgen import ForestConfig, generate_forest

    f = generate_forest(ForestConfig(seed=1, density_per_ha=300, saplings_per_ha=2000, branches_per_tree=2))
    cfg = PathConfig()
    p = plan_path(f, cfg)
    for sp in f.saplings:
        d = np.hypot(p[:, 0] - sp.x, p[:, 1] - sp.y).min()
        need = sp.diameter / 2 + cfg.sapling_clearance
        if sp.crown_radius > 0 and sp.crown_base < cfg.sapling_crown_below:
            need = max(need, sp.crown_radius + 0.25)
        assert d >= need - cfg.cell, (d, need)


def test_shrubs_are_passable_by_default_and_avoided_when_asked(forest):
    def inside(cfg):
        p = plan_path(forest, cfg)
        return min(np.hypot(p[:, 0] - sh.x, p[:, 1] - sh.y).min() - sh.radius - cfg.shrub_clearance for sh in forest.shrubs)

    assert forest.shrubs
    assert inside(PathConfig(lane_spacing=8.0, shrub_clearance=0.25)) >= -PathConfig().cell
    assert inside(PathConfig(lane_spacing=8.0)) < 1.0  # default: shrubs do not shape the path


def test_thick_roots_become_obstacles_when_asked():
    f = generate_forest(ForestConfig(seed=1, size_x=30, size_y=30, density_per_ha=600))
    trees = {t.tree_id: t for t in f.trees}
    cfg = PathConfig(root_hard_diameter=0.12)
    p = plan_path(f, cfg)
    for r in f.roots:
        if r.diameter <= 0.12:
            continue
        t = trees[r.tree_id]
        az = np.deg2rad(r.azimuth_deg)
        a = np.array([t.x, t.y])
        b = a + (0.5 * t.dbh + r.length) * np.array([np.cos(az), np.sin(az)])
        s = np.clip((p - a) @ (b - a) / np.dot(b - a, b - a), 0.0, 1.0)
        d = np.linalg.norm(p - (a + s[:, None] * (b - a)), axis=1).min()
        assert d >= r.diameter / 2 + cfg.root_hard_clearance - cfg.cell, (d, r.diameter)


def test_reversal_trim_and_shortcut_keep_path_free_and_remove_the_hairpin():
    from hb_sim.carrier import _shortcut, _trim_reversals

    occ = np.zeros((60, 40), bool)
    occ[20:40, 0:25] = True  # a wall with a corridor beside it
    # out along y = 30 to x = 50, back to x = 30, then up: a hairpin at (50, 30)
    path = [(x, 30) for x in range(10, 51)] + [(x, 30) for x in range(49, 29, -1)] + [(30, y) for y in range(31, 38)]
    dist = np.full(occ.shape, 5.0)
    dist[45:, :] = 0.5  # no room to turn near the tip
    trimmed = _trim_reversals(path, dist, room=2.0)
    assert max(x for x, _ in trimmed) < 50 and len(trimmed) < len(path)
    smooth = _shortcut(occ, path, 20)
    assert all(not occ[int(round(x)), int(round(y))] for x, y in smooth)
    assert smooth[0] == path[0] and smooth[-1] == path[-1]
