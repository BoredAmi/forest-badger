"""Kinematic sensor carrier for M2: a planned path through the plot, gait-like body motion, and an IMU
signal derived from the same trajectory. Pure numpy/scipy (no Isaac), so it is unit-tested.

The body pose is an explicit function of time, so position, velocity, acceleration and angular
velocity are mutually consistent; the IMU is computed from them (specific force and body rate) and then
corrupted with a MEMS noise model. That isolates LIO error from locomotion: drift measured on this
carrier is the estimator's, not the controller's. M5 replaces the carrier with a walking policy.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, label
from scipy.spatial.transform import Rotation as Rot

from forestgen import Forest
from forestgen.generator import stem_semi_axes

G = 9.81


# ---------------------------------------------------------------------------------------------- path
@dataclass
class PathConfig:
    pattern: str = "lawnmower"  # or "loop"
    lane_spacing: float = 10.0
    margin: float = 4.0  # m from the plot edge
    cell: float = 0.2  # occupancy grid resolution
    stem_clearance: float = 0.55  # body centre to stem surface (HB50 body is ~0.3 m wide)
    log_clearance: float = 0.6
    # Regrowth saplings (M4 clutter) are visual-only in Isaac (no colliders: real 1-4 cm regrowth bends), so without
    # this the robot would walk through them. Body centre to sapling stem; only plots with saplings are affected.
    sapling_clearance: float = 0.4
    sapling_crown_below: float = 0.9  # crowns starting lower than this (m) are avoided as a whole
    # Shrubs are porous and visual-only too. < 0 = off (carrier default: the path goes through them, as a legged
    # robot pushing through undergrowth would). >= 0: each shrub is an obstacle of its radius plus this (m).
    shrub_clearance: float = -1.0
    # Roots stand a few cm proud and the carrier rides at 0.32 m, so they are a soft cost, not walls:
    # cells within root_soft_m of a root axis cost root_cost extra per step.
    root_soft_m: float = 0.4
    root_cost: float = 3.0
    # Roots thicker than this (m) are hard obstacles, with root_hard_clearance from the root axis to the body
    # centre (inf = off, the carrier default). A walking policy trained on obstacles <= 12 cm fell over a
    # 16-17 cm root flare (s1_d800, gait policy, lane-end turn next to a 49 cm stem).
    root_hard_diameter: float = float("inf")
    root_hard_clearance: float = 0.45
    # Line-of-sight shortcutting of the A* path (0 = off, the carrier default): each vertex connects to the
    # farthest vertex up to about this far ahead along the path (m) whose straight segment stays in free cells. Removes the
    # zigzags and hairpins A* leaves (e.g. a detour into a snapped lane-end waypoint and straight back), which a
    # walking robot with a ~1 m turn radius overshoots by up to 1.9 m (gait policy: onto a 21 cm log, s3_d300).
    shortcut_m: float = 0.0
    # Lane waypoints inside an obstacle (0 = off: snap to the nearest free cell, which can sit in a pocket off the
    # lane and make A* detour in and straight back out). > 0: slide the waypoint along its lane towards the plot
    # centre to the first cell with at least this clearance (m) to any obstacle.
    waypoint_clearance: float = 0.0
    # Room to turn round (0 = off). A walking robot that cannot turn in place loops ~1 m wide where the path
    # reverses (out to a lane-end waypoint in a dead end and straight back). > 0: such out-and-back tips are cut
    # back until the turning point has at least this clearance (m) to any obstacle.
    reversal_room: float = 0.0
    reversal_min_deg: float = 150.0  # heading change over +-1 m that counts as a reversal


def occupancy(forest: Forest, cfg: PathConfig) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Grids (nx, ny): cells the body centre must avoid, and cells near roots (soft cost); + (x0, y0)."""
    c = forest.config
    x0, y0 = 0.0, 0.0
    nx, ny = int(np.ceil(c.size_x / cfg.cell)) + 1, int(np.ceil(c.size_y / cfg.cell)) + 1
    X, Y = np.meshgrid(x0 + cfg.cell * np.arange(nx), y0 + cfg.cell * np.arange(ny), indexing="ij")
    occ = np.zeros((nx, ny), bool)
    trees = {t.tree_id: t for t in forest.trees}
    for t in forest.trees:
        a, _ = stem_semi_axes(t, 0.0)  # widest section (root collar)
        occ |= np.hypot(X - t.x, Y - t.y) < a + cfg.stem_clearance

    def segment(ax, ay, bx, by, r):
        abx, aby = bx - ax, by - ay
        s = np.clip(((X - ax) * abx + (Y - ay) * aby) / (abx**2 + aby**2), 0.0, 1.0)
        return np.hypot(X - (ax + s * abx), Y - (ay + s * aby)) < r

    near_root = np.zeros_like(occ)
    for r in forest.roots:
        t = trees[r.tree_id]
        az = np.deg2rad(r.azimuth_deg)
        L = 0.5 * t.dbh + r.length
        near_root |= segment(t.x, t.y, t.x + L * np.cos(az), t.y + L * np.sin(az), cfg.root_soft_m)
        if r.diameter > cfg.root_hard_diameter:
            occ |= segment(t.x, t.y, t.x + L * np.cos(az), t.y + L * np.sin(az), r.diameter / 2 + cfg.root_hard_clearance)
    for sp in getattr(forest, "saplings", []):
        # a crown that starts below the LiDAR (~0.85 m) is an obstacle of its own radius
        r = sp.crown_radius + 0.25 if sp.crown_radius > 0 and sp.crown_base < cfg.sapling_crown_below else 0.0
        occ |= np.hypot(X - sp.x, Y - sp.y) < max(sp.diameter / 2 + cfg.sapling_clearance, r)
    if cfg.shrub_clearance >= 0:
        for sh in forest.shrubs:
            occ |= np.hypot(X - sh.x, Y - sh.y) < sh.radius + cfg.shrub_clearance
    for lg in forest.logs:
        yaw = np.deg2rad(lg.yaw_deg)
        dx, dy = 0.5 * lg.length * np.cos(yaw), 0.5 * lg.length * np.sin(yaw)
        occ |= segment(lg.x - dx, lg.y - dy, lg.x + dx, lg.y + dy, lg.diameter / 2 + cfg.log_clearance)
    # keep the path inside the plot
    m = int(round(cfg.margin / cfg.cell))
    occ[:m, :] = occ[-m:, :] = True
    occ[:, :m] = occ[:, -m:] = True
    return occ, near_root, x0, y0


def _astar(occ: np.ndarray, start: tuple[int, int], goal: tuple[int, int], clearance_cost: np.ndarray) -> list:
    nx, ny = occ.shape
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]  # fmt: skip
    g = {start: 0.0}
    parent = {}
    openq = [(0.0, start)]
    while openq:
        _, cur = heapq.heappop(openq)
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1]
        for dx, dy, w in moves:
            nb = (cur[0] + dx, cur[1] + dy)
            if not (0 <= nb[0] < nx and 0 <= nb[1] < ny) or occ[nb]:
                continue
            ng = g[cur] + w * (1.0 + clearance_cost[nb])
            if ng < g.get(nb, np.inf):
                g[nb] = ng
                parent[nb] = cur
                heapq.heappush(openq, (ng + np.hypot(goal[0] - nb[0], goal[1] - nb[1]), nb))
    raise RuntimeError(f"no path from {start} to {goal}")


def _nearest_free(free: np.ndarray, ij: tuple[int, int]) -> tuple[int, int]:
    cells = np.argwhere(free)
    k = np.argmin(np.hypot(cells[:, 0] - ij[0], cells[:, 1] - ij[1]))
    return int(cells[k, 0]), int(cells[k, 1])


def plan_path(forest: Forest, cfg: PathConfig | None = None) -> np.ndarray:
    """Collision-free (x, y) polyline visiting the coverage waypoints. Spacing ~cfg.cell.
    Waypoints are snapped into the largest connected free region, so every leg is reachable."""
    cfg = cfg or PathConfig()
    c = forest.config
    occ, near_root, x0, y0 = occupancy(forest, cfg)
    labels, n = label(~occ, structure=np.ones((3, 3)))
    if n == 0:
        raise RuntimeError("plot has no free space for the carrier")
    largest = labels == (np.argmax(np.bincount(labels.ravel())[1:]) + 1)
    occ = ~largest
    # prefer cells away from obstacles (within 1.5 m) and off roots
    dist = distance_transform_edt(~occ) * cfg.cell
    clearance_cost = 2.0 * np.clip(1.5 - dist, 0, None) + cfg.root_cost * near_root

    lo, hi_x, hi_y = cfg.margin + 0.5, c.size_x - cfg.margin - 0.5, c.size_y - cfg.margin - 0.5
    if cfg.pattern == "lawnmower":
        wps = []
        for k, y in enumerate(np.arange(lo, hi_y + 1e-9, cfg.lane_spacing)):
            xs = (lo, hi_x) if k % 2 == 0 else (hi_x, lo)
            wps += [(xs[0], y), (xs[1], y)]
    elif cfg.pattern == "loop":
        wps = [(lo, lo), (hi_x, lo), (hi_x, hi_y), (lo, hi_y), (lo, lo)]
    else:
        raise ValueError(cfg.pattern)
    if cfg.waypoint_clearance > 0 and cfg.pattern == "lawnmower":
        wps = [_slide_along_lane(wp, dist, largest, cfg, (x0, y0), c.size_x / 2) for wp in wps]
    cells = [_nearest_free(largest, (int(round((x - x0) / cfg.cell)), int(round((y - y0) / cfg.cell)))) for x, y in wps]
    path = [cells[0]]
    for a, b in zip(cells[:-1], cells[1:]):
        path += _astar(occ, a, b, clearance_cost)[1:]
    if cfg.reversal_room > 0:
        path = _trim_reversals(path, dist, cfg.reversal_room, min_turn_deg=cfg.reversal_min_deg)
    if cfg.shortcut_m > 0:
        path = _shortcut(occ, path, int(cfg.shortcut_m / cfg.cell))
    xy = np.array(path, float) * cfg.cell + (x0, y0)
    return xy


def _slide_along_lane(wp, dist: np.ndarray, free: np.ndarray, cfg: PathConfig, origin, x_mid: float):
    """Move a lane waypoint along x towards x_mid until its cell is free with >= waypoint_clearance."""
    x, y = wp
    step = cfg.cell * (1.0 if x < x_mid else -1.0)
    for _ in range(int(abs(x_mid - x) / cfg.cell)):
        i, j = int(round((x - origin[0]) / cfg.cell)), int(round((y - origin[1]) / cfg.cell))
        if free[i, j] and dist[i, j] >= cfg.waypoint_clearance:
            return (x, y)
        x += step
    return wp


def _trim_reversals(path: list, dist: np.ndarray, room: float, arm: int = 5, min_turn_deg: float = 150.0) -> list:
    """Cut out-and-back tips back to a point with >= room clearance (dist: clearance per cell, m)."""
    p = np.asarray(path, float)
    n = len(p)
    cut = np.zeros(n, bool)
    t = arm
    while t < n - arm:
        a, b = p[t] - p[t - arm], p[t + arm] - p[t]
        cosang = np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
        if cosang > -np.cos(np.deg2rad(180.0 - min_turn_deg)):  # heading change below min_turn_deg: not a reversal
            t += 1
            continue
        k = 0  # walk back along both legs while they run together and there is no room yet
        while (t - k - 1 >= 0 and t + k + 1 < n and np.linalg.norm(p[t - k - 1] - p[t + k + 1]) < 5.0
               and dist[tuple(np.rint(p[t - k]).astype(int))] < room):  # fmt: skip
            k += 1
        cut[t - k + 1 : t + k] = True
        t += k + arm
    return [path[i] for i in range(n) if not cut[i]]


def _free_line(occ: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> bool:
    n = int(2 * max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
    i = np.rint(np.linspace(a[0], b[0], n + 1)).astype(int)
    j = np.rint(np.linspace(a[1], b[1], n + 1)).astype(int)
    return not occ[i, j].any()


def _shortcut(occ: np.ndarray, path: list, max_cells: int) -> list:
    """Greedy line-of-sight smoothing: from each kept vertex jump to the farthest of the next max_cells vertices
    that is visible through free cells; then resample to grid spacing."""
    out, i, n = [path[0]], 0, len(path)
    while i < n - 1:
        j = i + 1
        # only within max_cells of path length ahead (A* steps are 1 or 1.41 cells), so coverage is kept
        for k in range(min(n - 1, i + max_cells), i + 1, -1):
            if _free_line(occ, path[i], path[k]):
                j = k
                break
        out.append(path[j])
        i = j
    dense = [out[0]]
    for a, b in zip(out[:-1], out[1:]):
        m = max(int(np.ceil(np.hypot(b[0] - a[0], b[1] - a[1]))), 1)
        dense += [(a[0] + (b[0] - a[0]) * t / m, a[1] + (b[1] - a[1]) * t / m) for t in range(1, m + 1)]
    return dense


# ---------------------------------------------------------------------------------------- trajectory
@dataclass
class GaitConfig:
    """Body oscillation of a trotting quadruped (amplitudes are peak values)."""

    step_hz: float = 1.8  # gait cycle frequency
    bounce_m: float = 0.012  # vertical, at 2x step_hz
    roll_deg: float = 1.5  # at step_hz
    pitch_deg: float = 1.0  # at 2x step_hz
    yaw_deg: float = 0.8  # at step_hz


@dataclass
class Trajectory:
    t: np.ndarray  # (N,)
    pos: np.ndarray  # (N,3) world, body origin
    quat_wxyz: np.ndarray  # (N,4) world <- body
    vel_w: np.ndarray  # (N,3)
    acc_w: np.ndarray  # (N,3)
    angvel_b: np.ndarray  # (N,3)
    angvel_w: np.ndarray  # (N,3)
    length_m: float = 0.0

    @property
    def rate(self) -> float:
        return 1.0 / (self.t[1] - self.t[0])

    def index(self, t: float) -> int:
        return int(np.clip(round(t * self.rate), 0, len(self.t) - 1))

    def specific_force_b(self) -> np.ndarray:
        R = Rot.from_quat(self.quat_wxyz[:, [1, 2, 3, 0]])
        return R.inv().apply(self.acc_w + np.array([0.0, 0.0, G]))

    def to_tum(self, path, frame_offset_b=(0.0, 0.0, 0.0), every: int = 1) -> None:
        """Write 'time x y z qx qy qz qw' for a frame rigidly offset from the body (e.g. the LiDAR)."""
        R = Rot.from_quat(self.quat_wxyz[:, [1, 2, 3, 0]])
        p = self.pos + R.apply(np.asarray(frame_offset_b, float))
        q = self.quat_wxyz[:, [1, 2, 3, 0]]
        data = np.column_stack([self.t, p, q])[::every]
        np.savetxt(path, data, fmt="%.6f")


def build_trajectory(
    forest: Forest,
    path_xy: np.ndarray,
    speed: float = 0.6,
    stand_height: float = 0.32,
    gait: GaitConfig | None = None,
    rate: float = 400.0,
    settle_s: float = 2.0,
    max_yaw_rate: float = 0.6,
    accel: float = 0.5,
    ds: float = 0.02,
) -> Trajectory:
    """Time-parametrised body trajectory along `path_xy`, standing still for `settle_s` first (lets the LIO
    initialise its gravity/bias estimate, as on a real robot).

    Speed is `speed` on straights and limited in curves so the turn rate stays <= `max_yaw_rate` [rad/s]
    (|v * curvature|), with +-`accel` [m/s^2] limits, like a legged robot slowing for a turn. Heading follows the
    smoothed path tangent. (The first M2 run, kept as `*_fastturns`, had no curvature limit and spun at up to
    ~120 deg/s in lane-end U-turns.)
    """
    gait = gait or GaitConfig()
    # smooth the grid path in space, then resample uniformly by arc length
    xy = np.column_stack([gaussian_filter1d(path_xy[:, k], 4.0, mode="nearest") for k in range(2)])
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s_nodes = np.concatenate([[0.0], np.cumsum(seg)])
    length = float(s_nodes[-1])
    s_u = np.append(np.arange(0.0, length, ds), length)
    X, Y = np.interp(s_u, s_nodes, xy[:, 0]), np.interp(s_u, s_nodes, xy[:, 1])

    # heading along the path (smoothed over 0.3 m) and curvature -> curvature-limited speed profile
    heading = gaussian_filter1d(np.unwrap(np.arctan2(np.gradient(Y), np.gradient(X))), 0.3 / ds, mode="nearest")
    kappa = np.abs(np.gradient(heading, s_u))
    v_node = np.clip(max_yaw_rate / np.maximum(kappa, 1e-9), 0.05, speed)
    v_node[0] = v_node[-1] = 0.0
    seg_u = np.diff(s_u)
    for i in range(1, len(v_node)):  # acceleration limit
        v_node[i] = min(v_node[i], np.sqrt(v_node[i - 1] ** 2 + 2 * accel * seg_u[i - 1]))
    for i in range(len(v_node) - 2, -1, -1):  # deceleration limit
        v_node[i] = min(v_node[i], np.sqrt(v_node[i + 1] ** 2 + 2 * accel * seg_u[i]))
    v_mid = np.maximum((v_node[1:] + v_node[:-1]) / 2.0, 1e-3)
    t_nodes = settle_s + np.concatenate([[0.0], np.cumsum(seg_u / v_mid)])

    t = np.arange(0.0, t_nodes[-1] + 1e-9, 1.0 / rate)
    s = np.interp(t, t_nodes, s_u, left=0.0)
    v = np.interp(t, t_nodes, v_node, left=0.0)
    px, py = np.interp(s, s_u, X), np.interp(s, s_u, Y)
    sig = 0.15 * rate  # 0.15 s temporal smoothing removes residual kinks
    px, py = gaussian_filter1d(px, sig, mode="nearest"), gaussian_filter1d(py, sig, mode="nearest")
    yaw = np.interp(s, s_u, heading)

    # terrain-following height and attitude (body footprint 0.4 m x 0.3 m)
    ter = forest.terrain
    cy, sy = np.cos(yaw), np.sin(yaw)
    hf = ter.height(px + 0.2 * cy, py + 0.2 * sy)
    hb = ter.height(px - 0.2 * cy, py - 0.2 * sy)
    hl = ter.height(px - 0.15 * sy, py + 0.15 * cy)
    hr = ter.height(px + 0.15 * sy, py - 0.15 * cy)
    pitch_t = -np.arctan2(hf - hb, 0.4)  # nose up on an uphill (body y-axis rotation is +ve nose down)
    roll_t = np.arctan2(hl - hr, 0.3)
    pz = (hf + hb + hl + hr) / 4.0 + stand_height
    smooth = 0.2 * rate
    pitch_t, roll_t, pz = (gaussian_filter1d(a, smooth, mode="nearest") for a in (pitch_t, roll_t, pz))

    # gait oscillation, faded in/out with speed
    w = 2 * np.pi * gait.step_hz
    # legs keep stepping in slow turns: full amplitude while moving, 1 s fade in/out at start and end
    amp = np.clip(np.minimum(t - settle_s, t[-1] - t) / 1.0, 0.0, 1.0)
    pz = pz + amp * gait.bounce_m * np.sin(2 * w * t)
    roll = roll_t + amp * np.deg2rad(gait.roll_deg) * np.sin(w * t)
    pitch = pitch_t + amp * np.deg2rad(gait.pitch_deg) * np.sin(2 * w * t + 0.7)
    yaw = yaw + amp * np.deg2rad(gait.yaw_deg) * np.sin(w * t + 1.3)

    R = Rot.from_euler("ZYX", np.column_stack([yaw, pitch, roll]))
    pos = np.column_stack([px, py, pz])
    vel = np.gradient(pos, axis=0) * rate
    acc = np.gradient(vel, axis=0) * rate
    # body rate from consecutive orientations (central difference on the rotation group)
    rv = (R[2:] * R[:-2].inv()).as_rotvec() * rate / 2.0  # world-frame increments
    angvel_w = np.vstack([rv[:1], rv, rv[-1:]])
    angvel_b = R.inv().apply(angvel_w)
    q = R.as_quat()[:, [3, 0, 1, 2]]
    return Trajectory(t=t, pos=pos, quat_wxyz=q, vel_w=vel, acc_w=acc, angvel_b=angvel_b, angvel_w=angvel_w, length_m=length)


# -------------------------------------------------------------------------------------------- IMU
@dataclass
class ImuNoise:
    """MEMS IMU error model with Bosch BMI088-class values (continuous-time densities).

    gyro_nd  rad/s/sqrt(Hz)  white noise density    (BMI088: 0.014 deg/s/sqrt(Hz))
    acc_nd   m/s^2/sqrt(Hz)  white noise density    (BMI088: ~175 ug/sqrt(Hz))
    gyro_rw  rad/s^2/sqrt(Hz) bias random walk; acc_rw m/s^3/sqrt(Hz) bias random walk
    gyro_b0, acc_b0: std of the constant turn-on bias
    """

    gyro_nd: float = 2.4e-4
    acc_nd: float = 1.7e-3
    gyro_rw: float = 2.0e-5
    acc_rw: float = 2.0e-4
    gyro_b0: float = 3.0e-3
    acc_b0: float = 5.0e-2
    seed: int = 0
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self):
        self.rng = np.random.default_rng([self.seed, 7])

    def apply(self, gyro: np.ndarray, acc: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
        n, dt = len(gyro), 1.0 / rate
        r = self.rng
        gb = self.gyro_b0 * r.standard_normal(3) + np.cumsum(self.gyro_rw * np.sqrt(dt) * r.standard_normal((n, 3)), 0)
        ab = self.acc_b0 * r.standard_normal(3) + np.cumsum(self.acc_rw * np.sqrt(dt) * r.standard_normal((n, 3)), 0)
        g = gyro + gb + self.gyro_nd * np.sqrt(rate) * r.standard_normal((n, 3))
        a = acc + ab + self.acc_nd * np.sqrt(rate) * r.standard_normal((n, 3))
        return g, a

    def fast_lio_cov(self, rate: float) -> dict:
        """Per-sample variances for FAST-LIO2's acc_cov / gyr_cov / b_acc_cov / b_gyr_cov."""
        return {
            "acc_cov": float((self.acc_nd * np.sqrt(rate)) ** 2),
            "gyr_cov": float((self.gyro_nd * np.sqrt(rate)) ** 2),
            "b_acc_cov": float(self.acc_rw**2),
            "b_gyr_cov": float(self.gyro_rw**2),
        }
