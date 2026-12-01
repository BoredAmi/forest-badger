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
