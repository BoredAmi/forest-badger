"""Triangle meshes for forest objects, built with numpy only (no USD), so they can be unit-tested.

The simulator scene (hb_sim/forest_scene.py) turns these arrays into USD prims; the same arrays define
what the simulated LiDAR sees, so geometry here *is* the ground truth surface.

Stems follow the generator's own shape functions (stem_center / stem_semi_axes): every ring sits at a
vertical height h above the base, centred on the leaning axis, with the elliptical, tapered, buttressed
cross-section the generator defines. A ring is always placed exactly at breast height (1.3 m).
Bark noise is a sum of sinusoids with integer angular frequency, so it averages to zero around every
ring and leaves the breast-height diameter unchanged in expectation.
"""

from __future__ import annotations

import numpy as np

from .generator import BREAST_HEIGHT, Forest, Log, Root, Shrub, Tree, branch_axis, sapling_axis, sapling_crown_points, stem_center, stem_semi_axes
from .terrain import Terrain

BURY = 0.3  # m of stem/log below ground, so slopes and micro-relief never show a gap
Mesh = tuple[np.ndarray, np.ndarray]  # (vertices (N,3) float64, triangles (M,3) int32)


def _ring_heights(height: float) -> np.ndarray:
    """Ring heights relative to the stem base: dense near the ground and around breast height."""
    low = np.arange(-BURY, 2.5 + 1e-9, 0.1)
    mid = np.arange(3.0, min(8.0, height) + 1e-9, 0.5)
    high = np.arange(9.0, height + 1e-9, 1.0)
    h = np.unique(np.round(np.concatenate([low, mid, high, [BREAST_HEIGHT, height]]), 6))
    return h[h <= height]


def _tube_faces(n_rings: int, n_seg: int) -> np.ndarray:
    i = np.arange(n_rings - 1)[:, None] * n_seg
    j = np.arange(n_seg)[None, :]
    a, b = i + j, i + (j + 1) % n_seg
    c, d = b + n_seg, a + n_seg
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])


def _cap(first_vertex: int, n_seg: int, centre_index: int, flip: bool) -> np.ndarray:
    j = np.arange(n_seg)
    a, b = first_vertex + j, first_vertex + (j + 1) % n_seg
    c = np.full(n_seg, centre_index)
    return np.stack([a, c, b] if flip else [a, b, c], -1)


def bark_noise(rng: np.random.Generator, std: float, n_terms: int = 6):
    """Smooth zero-mean radial noise r(theta, h): integer angular orders keep each ring's mean at zero."""
    k = rng.integers(3, 13, n_terms)
    wavelength = rng.uniform(0.3, 1.5, n_terms)
    phase_t, phase_h = rng.uniform(0, 2 * np.pi, (2, n_terms))
    amp = std * np.sqrt(2.0 / n_terms)

    def f(theta: np.ndarray, h: np.ndarray) -> np.ndarray:
        th, hh = theta[..., None], h[..., None]
        return amp * np.sum(np.sin(k * th + phase_t) * np.cos(2 * np.pi * hh / wavelength + phase_h), axis=-1)

    return f


def stem_mesh(tree: Tree, bark_std: float = 0.0, seed: int = 0, n_seg: int = 32) -> Mesh:
    h = _ring_heights(tree.height)
    hp = np.clip(h, 0.0, None)  # below ground: keep the root-collar shape, no extrapolated flare
    a, b = stem_semi_axes(tree, hp)
    cx, cy = stem_center(tree, h)
    theta = 2 * np.pi * np.arange(n_seg) / n_seg
    T, _ = np.meshgrid(theta, h)
    phi = np.deg2rad(tree.ellipse_angle_deg)
    lx, ly = a[:, None] * np.cos(T), b[:, None] * np.sin(T)
    if bark_std > 0:
        # radial offset along the local ellipse normal; zero at the very top so the cap stays clean
        noise = bark_noise(np.random.default_rng([seed, 2, tree.tree_id]), bark_std)(T, np.broadcast_to(h[:, None], T.shape))
        nx, ny = np.cos(T) / a[:, None], np.sin(T) / b[:, None]
        nn = np.hypot(nx, ny)
        lx, ly = lx + noise * nx / nn, ly + noise * ny / nn
    x = cx[:, None] + lx * np.cos(phi) - ly * np.sin(phi)
    y = cy[:, None] + lx * np.sin(phi) + ly * np.cos(phi)
    z = np.broadcast_to(tree.z_base + h[:, None], x.shape)
    verts = np.stack([x, y, z], -1).reshape(-1, 3)
    top = len(verts)
    tx, ty = stem_center(tree, h[-1])
    verts = np.vstack([verts, [[float(tx), float(ty), tree.z_base + h[-1]]]])
    faces = np.concatenate([_tube_faces(len(h), n_seg), _cap((len(h) - 1) * n_seg, n_seg, top, flip=False)])
    return verts, faces.astype(np.int32)


def _swept_tube(centres: np.ndarray, radii: np.ndarray, direction: np.ndarray, n_seg: int) -> Mesh:
    """Tube along a straight horizontal direction through `centres` (K,3), circular sections, end caps."""
    d = direction / np.linalg.norm(direction)
    side = np.cross([0.0, 0.0, 1.0], d)
    side /= np.linalg.norm(side)
    up = np.cross(d, side)
    ang = 2 * np.pi * np.arange(n_seg) / n_seg
    ring = np.cos(ang)[:, None] * side + np.sin(ang)[:, None] * up  # (n_seg, 3)
    verts = (centres[:, None, :] + radii[:, None, None] * ring[None]).reshape(-1, 3)
    k = len(centres)
    verts = np.vstack([verts, centres[0], centres[-1]])
    faces = np.concatenate([
        _tube_faces(k, n_seg),
        _cap(0, n_seg, k * n_seg, flip=True),
        _cap((k - 1) * n_seg, n_seg, k * n_seg + 1, flip=False),
    ])  # fmt: skip
    return verts, faces.astype(np.int32)


def thin_tube(p0: np.ndarray, p1: np.ndarray, r0: float, r1: float, n_seg: int = 8) -> Mesh:
    """Straight tapered tube between two points, any direction (saplings, branches); closed ends."""
    d = np.asarray(p1, float) - np.asarray(p0, float)
    d /= np.linalg.norm(d)
    ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    side = np.cross(d, ref)
    side /= np.linalg.norm(side)
    up = np.cross(d, side)
    ang = 2 * np.pi * np.arange(n_seg) / n_seg
    ring = np.cos(ang)[:, None] * side + np.sin(ang)[:, None] * up
    verts = np.vstack([p0 + r0 * ring, p1 + r1 * ring, p0, p1])
    faces = np.concatenate([_tube_faces(2, n_seg), _cap(0, n_seg, 2 * n_seg, flip=True), _cap(n_seg, n_seg, 2 * n_seg + 1, flip=False)])
    return verts, faces.astype(np.int32)


def root_mesh(root: Root, tree: Tree, terrain: Terrain, n_rings: int = 8, n_seg: int = 10) -> Mesh:
    """Root from just inside the stem at the root collar out to its tip, ~40 % exposed above ground."""
    az = np.deg2rad(root.azimuth_deg)
    d = np.array([np.cos(az), np.sin(az), 0.0])
    a, b = stem_semi_axes(tree, 0.1)
    r_stem = float(min(a, b))
    s = np.linspace(0.0, root.length, n_rings)
    radius = 0.5 * root.diameter * (1.0 - 0.85 * s / root.length)
    start = r_stem * 0.6  # begin inside the stem so the junction is closed
    px, py = tree.x + (start + s) * d[0], tree.y + (start + s) * d[1]
    pz = terrain.height(px, py) + 0.4 * 2 * radius - radius  # top of root 0.8 r above ground
    return _swept_tube(np.stack([px, py, pz], -1), radius, d, n_seg)


def log_mesh(log: Log, terrain: Terrain, n_rings: int = 6, n_seg: int = 16) -> Mesh:
    yaw = np.deg2rad(log.yaw_deg)
    d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    r = log.diameter / 2.0
    s = np.linspace(-log.length / 2, log.length / 2, n_rings)
    px, py = log.x + s * d[0], log.y + s * d[1]
    # rests on the highest ground under it, sunk 15 % of its diameter into the litter
    z = float(np.max(terrain.height(px, py))) + r - 0.3 * r
    return _swept_tube(np.stack([px, py, np.full_like(px, z)], -1), np.full(n_rings, r), d, n_seg)


def shrub_spheres(shrub: Shrub, terrain: Terrain, seed: int, index: int) -> tuple[np.ndarray, np.ndarray]:
    """Porous shrub: small spheres (centres (K,3), radii (K,)) scattered in the shrub's ellipsoid.
    Gaps between leaves let some LiDAR beams through, unlike a solid blob."""
    rng = np.random.default_rng([seed, 4, index])
    vol = 4.0 / 3.0 * np.pi * shrub.radius**2 * shrub.height / 2.0
    k = int(np.clip(60 * vol, 12, 80))
    u = rng.uniform(-1, 1, (4 * k, 3))
    u = u[np.linalg.norm(u, axis=1) <= 1.0][:k]
    z0 = float(terrain.height(shrub.x, shrub.y)) + shrub.height / 2.0
    centres = np.column_stack([shrub.x + shrub.radius * u[:, 0], shrub.y + shrub.radius * u[:, 1], z0 + shrub.height / 2 * u[:, 2]])
    radii = rng.uniform(0.04, 0.12, len(centres))
    return centres, radii


def sapling_leaves(sapling, seed: int, index: int) -> tuple[np.ndarray, np.ndarray]:
    """Leafy crown of a sapling as small spheres (centres (K,3), radii (K,)), porous like the shrubs."""
    rng = np.random.default_rng([seed, 7, index])
    vol = 4.0 / 3.0 * np.pi * sapling.crown_radius**2 * (sapling.height - sapling.crown_base) / 2.0
    k = int(np.clip(150 * vol, 6, 120))
    u = rng.uniform(-1, 1, (4 * k, 3))
    u = u[np.linalg.norm(u, axis=1) <= 1.0][:k]
    return sapling_crown_points(sapling, u), rng.uniform(0.02, 0.05, len(u))


def terrain_mesh(forest: Forest, margin: float = 5.0, grid: float = 0.25) -> Mesh:
    c = forest.config
    xs = np.arange(-margin, c.size_x + margin + 1e-9, grid)
    ys = np.arange(-margin, c.size_y + margin + 1e-9, grid)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = forest.terrain.height(X, Y)
    nx, ny = X.shape
    idx = np.arange(nx * ny).reshape(nx, ny)
    a, b, cc, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tris = np.stack([np.stack([a, b, cc], 1), np.stack([a, cc, d], 1)], 1).reshape(-1, 3)
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1), tris.astype(np.int32)


def forest_meshes(forest: Forest) -> dict:
    """All geometry of a plot: {'terrain': Mesh, 'stems': [Mesh], 'roots': [Mesh], 'logs': [Mesh],
    'shrub_spheres': (centres, radii), 'saplings': [Mesh], 'branches': [Mesh]}. Deterministic for a given Forest."""
    cfg = forest.config
    trees = {t.tree_id: t for t in forest.trees}
    sc, sr = [], []
    for i, s in enumerate(forest.shrubs):
        c, r = shrub_spheres(s, forest.terrain, cfg.seed, i)
        sc.append(c)
        sr.append(r)
    for i, sp in enumerate(forest.saplings):  # sapling crowns join the shrub leaves (same instancer in Isaac)
        if sp.crown_radius > 0:
            c, r = sapling_leaves(sp, cfg.seed, i)
            sc.append(c)
            sr.append(r)
    return {
        "terrain": terrain_mesh(forest),
        "stems": [stem_mesh(t, cfg.bark_noise_std, cfg.seed) for t in forest.trees],
        "roots": [root_mesh(r, trees[r.tree_id], forest.terrain) for r in forest.roots],
        "logs": [log_mesh(lg, forest.terrain) for lg in forest.logs],
        "shrub_spheres": (np.concatenate(sc) if sc else np.empty((0, 3)), np.concatenate(sr) if sr else np.empty(0)),
        "saplings": [thin_tube(*sapling_axis(sp), sp.diameter / 2 * 1.1, 0.004) for sp in forest.saplings],
        "branches": [thin_tube(*branch_axis(b, trees[b.tree_id]), b.diameter / 2, 0.003, n_seg=6) for b in forest.branches],
    }
