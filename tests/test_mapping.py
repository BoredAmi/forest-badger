"""Mapping / odometry-evaluation tools (need the project venv: rosbags, evo)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

pytest.importorskip("rosbags")
pytest.importorskip("evo")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "mapping"))
sys.path.insert(0, str(REPO / "eval"))

from build_map import MapJob  # noqa: E402
from eval_odometry import score  # noqa: E402
from pose_sensitivity import perturb  # noqa: E402


def _trajectory(n=2001, dt=0.01):
    t = 1000.0 + np.arange(n) * dt
    pos = np.column_stack([0.6 * (t - t[0]), 0.2 * np.sin(t - t[0]), np.zeros(n)])
    rot = Rot.from_euler("z", 0.3 * (t - t[0]))
    return t, pos, rot


def _write_tum(path, t, pos, rot):
    np.savetxt(path, np.column_stack([t, pos, rot.as_quat()]), fmt="%.9f")


def test_static_point_maps_to_itself_under_motion(tmp_path):
    t, pos, rot = _trajectory()
    _write_tum(tmp_path / "gt.tum", t, pos, rot)
    job = MapJob(tmp_path / "m.npy", tmp_path / "gt.tum", voxel=0.001)
    world = np.array([[5.0, 3.0, 1.0], [8.0, -2.0, 0.5]])
    for k in range(0, len(t) - 10, 10):  # one 'scan' per 10 samples, one point per sample
        tp = t[k : k + 10]
        R, P = Rot.from_quat(np.loadtxt(tmp_path / "gt.tum")[k : k + 10, 4:8]), pos[k : k + 10]
        p_s = R.inv().apply(world[k // 10 % 2] - P)
        job.add(tp, p_s)
    job.finish(1)
    m = np.load(tmp_path / "m.npy")
    d = np.min(np.linalg.norm(m[:, None, :] - world[None], axis=2), axis=1)
    assert d.max() < 2e-3


def test_start_pose_alignment_undoes_the_odometry_frame(tmp_path):
    t, pos, rot = _trajectory()
    _write_tum(tmp_path / "gt.tum", t, pos, rot)
    A_R, A_t = Rot.from_euler("xyz", [0.1, -0.2, 1.0]), np.array([3.0, -4.0, 1.0])
    _write_tum(tmp_path / "est.tum", t, A_R.apply(pos) + A_t, A_R * rot)  # same motion, other frame
    job = MapJob(tmp_path / "m.npy", tmp_path / "est.tum", align_to=tmp_path / "gt.tum")
    assert np.abs(job.pos - pos).max() < 1e-6


def test_odometry_score_zero_for_truth_and_detects_heading_error(tmp_path):
    t, pos, rot = _trajectory()
    _write_tum(tmp_path / "gt.tum", t, pos, rot)
    r = score(tmp_path / "gt.tum", tmp_path / "gt.tum")
    assert r["ate_rmse_m"] < 1e-6 and r["end_drift_pct"] < 1e-6
    yaw = Rot.from_euler("z", np.deg2rad(2.0) * (t - t[0]) / (t[-1] - t[0]))  # 2 deg accumulated
    _write_tum(tmp_path / "est.tum", t, yaw.apply(pos), yaw * rot)
    r = score(tmp_path / "gt.tum", tmp_path / "est.tum")
    assert r["end_yaw_err_deg"] == pytest.approx(2.0, abs=0.01)
    assert r["end_drift_pct"] > 1.0


def test_perturbation_hits_target_size_and_starts_at_zero(tmp_path):
    t, pos, rot = _trajectory()
    T = np.column_stack([t, pos, rot.as_quat()])
    P = perturb(T, "position", 0.05, 5.0, seed=1)
    e = P[:, 1:4] - T[:, 1:4]
    assert np.sqrt(np.mean(np.sum(e**2, axis=1))) == pytest.approx(0.05, rel=1e-6)
    assert np.linalg.norm(e[0]) < 1e-9
    Y = perturb(T, "yaw", 0.5, 5.0, seed=1)
    dyaw = (Rot.from_quat(T[:, 4:8]).inv() * Rot.from_quat(Y[:, 4:8])).as_euler("xyz")[:, 2]
    assert np.degrees(np.sqrt(np.mean(dyaw**2))) == pytest.approx(0.5, rel=1e-3)
