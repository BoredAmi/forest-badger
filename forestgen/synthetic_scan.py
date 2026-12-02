"""Geometric scan proxy used to develop and test the inventory pipeline before Isaac Sim is running.

This is NOT a LiDAR model. It samples stem surfaces and keeps the points that a sensor on a
path could see:
  - back-face culling (the point's surface normal must face the viewpoint),
  - occlusion by other stems (each treated as a vertical cylinder in 2D),
  - vertical field of view,
  - point density that drops with range as (ref_range / d)^2,
  - isotropic Gaussian noise.
It does not model beam patterns, mixed pixels, multi-return or foliage. Ground, logs and shrubs
are sampled as clutter without occlusion. Saplings and branches (thin tubes) are sampled on the side facing
the nearest viewpoint, with the same range falloff as stems but no occlusion. Real sensor data comes from Isaac Sim (M0–M2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .generator import Forest, branch_axis, sapling_axis, sapling_crown_points, stem_center, stem_semi_axes


@dataclass
class ScanConfig:
    sensor_height: float = 0.55  # roughly an HB40 back-mounted LiDAR
    lane_spacing: float = 8.0
    step: float = 3.0
    margin: float = 2.0
    max_range: float = 25.0
    ref_range: float = 6.0
    vertical_half_fov_deg: float = 45.0  # e.g. Ouster OS0
    stem_density: float = 800.0  # points / m^2 of stem surface before visibility
    stem_scan_height: float = 4.0
    ground_density: float = 30.0
    log_density: float = 300.0
    shrub_density: float = 200.0  # points / m^3
    sapling_leaf_density: float = 1500.0  # points / m^3 in sapling crowns (dense regrowth foliage)
    range_noise: float = 0.01
    occlusion: bool = True
    seed: int = 0


def serpentine_path(forest: Forest, cfg: ScanConfig) -> np.ndarray:
    """Lawnmower viewpoints (V, 3); drops any that would sit inside or touching a stem."""
    c = forest.config
    lanes = np.arange(cfg.margin, c.size_y - cfg.margin + 1e-9, cfg.lane_spacing)
    pts = []
    for k, y in enumerate(lanes):
        xs = np.arange(cfg.margin, c.size_x - cfg.margin + 1e-9, cfg.step)
        if k % 2:
            xs = xs[::-1]
        pts.extend((x, y) for x in xs)
    xy = np.asarray(pts, dtype=float)
    if forest.trees:
        txy = np.array([[t.x, t.y] for t in forest.trees])
        tr = np.array([0.5 * t.dbh for t in forest.trees])
        d = np.linalg.norm(xy[:, None, :] - txy[None, :, :], axis=2) - tr[None, :]
        xy = xy[d.min(axis=1) > 0.4]
    z = forest.terrain.height(xy[:, 0], xy[:, 1]) + cfg.sensor_height
    return np.column_stack([xy, z])


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _sample_stems(forest: Forest, cfg: ScanConfig, rng: np.random.Generator):
    """Yield (points (n,3), normals (n,2)) per stem."""
    for t in forest.trees:
        h_max = min(cfg.stem_scan_height, t.height)
        n = max(int(cfg.stem_density * np.pi * t.dbh * h_max), 10)
        h = rng.uniform(0.0, h_max, n)
        th = rng.uniform(0.0, 2.0 * np.pi, n)
        a, b = stem_semi_axes(t, h)
        cx, cy = stem_center(t, h)
        phi = np.deg2rad(t.ellipse_angle_deg)
        c, s = np.cos(phi), np.sin(phi)
        lx, ly = a * np.cos(th), b * np.sin(th)
        px = cx + lx * c - ly * s
        py = cy + lx * s + ly * c
        nx_l, ny_l = np.cos(th) / a, np.sin(th) / b
        nx = nx_l * c - ny_l * s
        ny = nx_l * s + ny_l * c
        nn = np.hypot(nx, ny)
        yield np.column_stack([px, py, t.z_base + h]), np.column_stack([nx / nn, ny / nn])


def _visible_stem_points(forest: Forest, cfg: ScanConfig, vps: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    txy = np.array([[t.x, t.y] for t in forest.trees])
    trad = np.array([0.55 * t.dbh * (1.0 + t.ellipticity / 2.0) for t in forest.trees])
    # per-viewpoint geometry of every stem: distance, bearing, angular half-width
    dvec = txy[None, :, :] - vps[:, None, :2]
    dist = np.linalg.norm(dvec, axis=2)
    bearing = np.arctan2(dvec[..., 1], dvec[..., 0])
    halfw = np.arcsin(np.clip(trad[None, :] / np.maximum(dist, 1e-6), 0.0, 1.0))
    tan_fov = np.tan(np.deg2rad(cfg.vertical_half_fov_deg))

    kept = []
    for i, (P, N) in enumerate(_sample_stems(forest, cfg, rng)):
        vids = np.flatnonzero(dist[:, i] < cfg.max_range + trad[i])
        if vids.size == 0:
            continue
        V = vps[vids]
        D = V[:, None, :2] - P[None, :, :2]  # point -> viewpoint
        d2 = np.linalg.norm(D, axis=2)
        dz = P[None, :, 2] - V[:, None, 2]
        d3 = np.hypot(d2, dz)
        vis = (np.einsum("vnk,nk->vn", D, N) > 0.0) & (d3 < cfg.max_range) & (np.abs(dz) <= tan_fov * d2)
        if cfg.occlusion:
            theta_p = np.arctan2(-D[..., 1], -D[..., 0])  # bearing viewpoint -> point
            for row, v in enumerate(vids):
                cand = np.flatnonzero(
                    (dist[v] < dist[v, i])
                    & (np.abs(_wrap(bearing[v] - bearing[v, i])) < halfw[v] + halfw[v, i])
                )
                cand = cand[cand != i]
                for j in cand:
                    occ = (np.abs(_wrap(theta_p[row] - bearing[v, j])) < halfw[v, j]) & (d2[row] > dist[v, j])
                    vis[row] &= ~occ
        any_vis = vis.any(axis=0)
        if not any_vis.any():
            continue
        dmin = np.where(vis, d3, np.inf).min(axis=0)[any_vis]
        keep_p = np.minimum(1.0, (cfg.ref_range / np.maximum(dmin, 1e-6)) ** 2)
        Pv = P[any_vis][rng.uniform(size=keep_p.size) < keep_p]
        kept.append(Pv)
    return np.concatenate(kept) if kept else np.empty((0, 3))


def _clutter(forest: Forest, cfg: ScanConfig, rng: np.random.Generator) -> np.ndarray:
    c, ter = forest.config, forest.terrain
    parts = []
    n = int(cfg.ground_density * c.size_x * c.size_y)
    gx, gy = rng.uniform(0, c.size_x, n), rng.uniform(0, c.size_y, n)
    parts.append(np.column_stack([gx, gy, ter.height(gx, gy)]))
    for lg in forest.logs:
        r = lg.diameter / 2.0
        n = max(int(cfg.log_density * np.pi * r * lg.length), 5)  # upper half surface
        s = rng.uniform(-lg.length / 2, lg.length / 2, n)
        ang = rng.uniform(0.0, np.pi, n)
        yaw = np.deg2rad(lg.yaw_deg)
        ax, ay = lg.x + s * np.cos(yaw), lg.y + s * np.sin(yaw)
        px = ax + r * np.cos(ang) * -np.sin(yaw)
        py = ay + r * np.cos(ang) * np.cos(yaw)
        pz = ter.height(ax, ay) + r + r * np.sin(ang)
        parts.append(np.column_stack([px, py, pz]))
    for sh in forest.shrubs:
        vol = 4.0 / 3.0 * np.pi * sh.radius**2 * sh.height / 2.0
        n = max(int(cfg.shrub_density * vol), 5)
        u = rng.uniform(-1, 1, (3 * n, 3))
        u = u[np.linalg.norm(u, axis=1) <= 1.0][:n]
        z0 = ter.height(sh.x, sh.y) + sh.height / 2.0
        parts.append(np.column_stack([sh.x + sh.radius * u[:, 0], sh.y + sh.radius * u[:, 1], z0 + sh.height / 2 * u[:, 2]]))
    return np.concatenate(parts)


def _thin_tubes(forest: Forest, cfg: ScanConfig, vps: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    trees = {t.tree_id: t for t in forest.trees}
    segs = [(*sapling_axis(sp), sp.diameter / 2) for sp in forest.saplings]
    segs += [(*branch_axis(b, trees[b.tree_id]), b.diameter / 2) for b in forest.branches]
    if not segs:
        return np.empty((0, 3))
    out = []
    for p0, p1, r in segs:
        axis = p1 - p0
        length = float(np.linalg.norm(axis))
        d = axis / length
        ref = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(d, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        n = max(int(cfg.stem_density * 2 * np.pi * r * length), 3)
        t, th = rng.uniform(0, 1, n), rng.uniform(0, 2 * np.pi, n)
        rr = r * (1 - 0.8 * t)  # taper
        nrm = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
        P = p0 + t[:, None] * axis + rr[:, None] * nrm
        dv = vps[None, :, :] - P[:, None, :]
        dist = np.linalg.norm(dv, axis=2)
        k = dist.argmin(axis=1)
        dmin = dist[np.arange(n), k]
        facing = np.einsum("nk,nk->n", dv[np.arange(n), k], nrm) > 0
        keep = facing & (dmin < cfg.max_range) & (rng.uniform(size=n) < np.minimum(1.0, (cfg.ref_range / np.maximum(dmin, 1e-6)) ** 2))
        out.append(P[keep])
    for sp in forest.saplings:
        if sp.crown_radius <= 0:
            continue
        vol = 4.0 / 3.0 * np.pi * sp.crown_radius**2 * (sp.height - sp.crown_base) / 2.0
        n = max(int(cfg.sapling_leaf_density * vol), 5)
        u = rng.uniform(-1, 1, (3 * n, 3))
        out.append(sapling_crown_points(sp, u[np.linalg.norm(u, axis=1) <= 1.0][:n]))
    return np.concatenate(out)


def simulate_scan(forest: Forest, cfg: ScanConfig | None = None, viewpoints: np.ndarray | None = None) -> np.ndarray:
    """Return an (N, 3) float32 point cloud of the plot in world coordinates."""
    cfg = cfg or ScanConfig()
    rng = np.random.default_rng(cfg.seed)
    vps = serpentine_path(forest, cfg) if viewpoints is None else np.asarray(viewpoints, dtype=float)
    stems = _visible_stem_points(forest, cfg, vps, rng) if forest.trees else np.empty((0, 3))
    pts = np.concatenate([stems, _clutter(forest, cfg, rng), _thin_tubes(forest, cfg, vps, rng)])
    if cfg.range_noise > 0:
        pts = pts + rng.normal(0.0, cfg.range_noise, pts.shape)
    return pts.astype(np.float32)
