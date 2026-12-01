"""Velocity commands that make a locomotion policy follow a planned (x, y) path (M5: policy-driven M2 runs).

Pure pursuit on the polyline from hb_sim.carrier.plan_path, shaped for what the HB50 forest + turn policy
tracks in sim2sim:
- walking 0.3-1.0 m/s with yaw rates up to ~0.5 rad/s is tracked well, so the cruise command is 0.5 m/s with
  |w_z| <= 0.6 rad/s;
- below ~0.3 m/s it under-tracks, so the forward command never drops below `min_speed` while walking;
- large heading errors (lane-end U-turns) are handled by a tight walking turn: 0.3 m/s with 0.8 rad/s gives
  ~0.2 m/s and ~0.75 rad/s in sim2sim, a ~0.3 m radius. Turning in place is avoided: it under-tracks, and in the
  first policy-driven run (s1_d300, 10 deg slope) it stalled half-way through a U-turn for good.
No Isaac imports: unit-tested in tests/test_follower.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def wrap(a: float) -> float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class FollowerConfig:
    speed: float = 0.5  # cruise forward command [m/s]
    min_speed: float = 0.3  # lowest forward command while walking [m/s]
    lookahead: float = 0.8  # pure-pursuit lookahead along the path [m]
    k_yaw: float = 1.5  # yaw-rate gain on the heading error to the lookahead point [1/s]
    max_yaw_rate: float = 0.6  # while walking [rad/s]
    turn_enter: float = 0.9  # heading error that triggers the tight turn [rad] (~52 deg)
    turn_exit: float = 0.25  # ... and that ends it [rad]
    turn_rate: float = 0.8  # tight-turn yaw command [rad/s]
    turn_speed: float = 0.3  # tight-turn forward command [m/s] (0 = turn in place)
    goal_tol: float = 0.4  # end of path reached [m]
    search_window: float = 3.0  # how far ahead of the current progress to search for the closest point [m]


class PathFollower:
    def __init__(self, path_xy: np.ndarray, cfg: FollowerConfig | None = None):
        self.cfg = cfg or FollowerConfig()
        p = np.asarray(path_xy, float)
        keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]
        self.p = p[keep]
        seg = np.diff(self.p, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.s_cum = np.r_[0.0, np.cumsum(self.seg_len)]
        self.length = float(self.s_cum[-1])
        self.s = 0.0  # progress along the path [m]
        self.turning = False
        self.done = False

    def point_at(self, s: float) -> np.ndarray:
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.clip(np.searchsorted(self.s_cum, s, side="right") - 1, 0, len(self.seg_len) - 1))
        f = 0.0 if self.seg_len[i] == 0 else (s - self.s_cum[i]) / self.seg_len[i]
        return self.p[i] + f * (self.p[i + 1] - self.p[i])

    def _project(self, xy: np.ndarray) -> float:
        """Arc length of the closest path point within [s, s + search_window] (progress never goes back)."""
        lo, hi = self.s, min(self.length, self.s + self.cfg.search_window)
        i0 = max(0, int(np.searchsorted(self.s_cum, lo, side="right")) - 1)
        i1 = min(len(self.seg_len), int(np.searchsorted(self.s_cum, hi, side="right")))
        a, b = self.p[i0:i1], self.p[i0 + 1 : i1 + 1]
        ab = b - a
        L2 = np.maximum(np.sum(ab * ab, axis=1), 1e-12)
        t = np.clip(np.sum((xy - a) * ab, axis=1) / L2, 0.0, 1.0)
        d = np.linalg.norm(a + t[:, None] * ab - xy, axis=1)
        k = int(np.argmin(d))
        return float(np.clip(self.s_cum[i0 + k] + t[k] * self.seg_len[i0 + k], lo, hi))

    def command(self, xy, yaw: float) -> tuple[float, float, float]:
        """(v_x, v_y, w_z) body-frame command for the current planar pose; (0, 0, 0) once the end is reached."""
        c, xy = self.cfg, np.asarray(xy, float)
        if self.done:
            return 0.0, 0.0, 0.0
        self.s = self._project(xy)
        if self.length - self.s < c.goal_tol and np.linalg.norm(self.p[-1] - xy) < c.goal_tol:
            self.done = True
            return 0.0, 0.0, 0.0
        target = self.point_at(self.s + c.lookahead)
        err = wrap(float(np.arctan2(*(target - xy)[::-1])) - yaw)
        if self.turning and abs(err) < c.turn_exit:
            self.turning = False
        elif not self.turning and abs(err) > c.turn_enter:
            self.turning = True
        if self.turning:
            return c.turn_speed, 0.0, float(np.sign(err) * c.turn_rate)
        v = max(c.min_speed, c.speed * float(np.cos(err)))
        return v, 0.0, float(np.clip(c.k_yaw * err, -c.max_yaw_rate, c.max_yaw_rate))
