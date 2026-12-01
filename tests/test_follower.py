import numpy as np

from hb_sim.follower import FollowerConfig, PathFollower, wrap


def simulate(path, start_yaw=0.0, track=(1.0, 1.0), lateral_drift=0.0, dt=0.02, t_max=900.0):
    """Unicycle that executes the command with gains `track` (forward, yaw) plus a sideways drift [m/s]."""
    f = PathFollower(path)
    xy, yaw, t, max_dev = np.array(path[0], float), start_yaw, 0.0, 0.0
    while not f.done and t < t_max:
        vx, vy, wz = f.command(xy, yaw)
        vx, wz = vx * track[0], wz * track[1]
        c, s = np.cos(yaw), np.sin(yaw)
        xy = xy + dt * np.array([c * vx - s * (vy + lateral_drift), s * vx + c * (vy + lateral_drift)])
        yaw = wrap(yaw + dt * wz)
        t += dt
        d = np.min(np.linalg.norm(np.asarray(path) - xy, axis=1))
        max_dev = max(max_dev, d)
    return f, t, max_dev


def lawnmower():
    pts = []
    for i, y in enumerate(np.arange(0, 31, 10)):
        xs = np.arange(0, 40.01, 0.25)
        pts += [(x, y) for x in (xs if i % 2 == 0 else xs[::-1])]
        if y < 30:
            x_end = 40.0 if i % 2 == 0 else 0.0
            pts += [(x_end, y + d) for d in np.arange(0.25, 10, 0.25)]
    return np.array(pts)


def test_follows_lawnmower_with_ideal_tracking():
    path = lawnmower()
    f, t, dev = simulate(path)
    assert f.done
    assert dev < 0.5
    assert t < 1.6 * f.length / FollowerConfig().speed + 60


def test_follows_with_policy_like_under_tracking_and_drift():
    # sim2sim of the forest + turn policy: turn rates ~70 % of command, ~0.06 m/s sideways drift
    path = lawnmower()
    f, t, dev = simulate(path, track=(0.95, 0.7), lateral_drift=-0.06)
    assert f.done
    assert dev < 0.8


def test_tight_turn_when_facing_away():
    path = np.array([(x, 0.0) for x in np.arange(0, 10.01, 0.25)])
    f = PathFollower(path)
    vx, vy, wz = f.command(np.array([0.0, 0.0]), np.pi)
    assert vx == FollowerConfig().turn_speed and abs(wz) == FollowerConfig().turn_rate


def test_follows_with_measured_tight_turn_tracking():
    # sim2sim: (0.3 m/s, 0.8 rad/s) -> ~(0.2, 0.75)
    path = lawnmower()
    f, t, dev = simulate(path, track=(0.7, 0.92), lateral_drift=-0.06)
    assert f.done
    assert dev < 0.8
