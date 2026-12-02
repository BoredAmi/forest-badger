import hashlib

import numpy as np
import pytest

from forest_inventory.fitting import fit_circle_geometric
from forestgen import ForestConfig, generate_forest
from forestgen.generator import BREAST_HEIGHT
from forestgen.meshes import _ring_heights, forest_meshes, shrub_spheres, stem_mesh


def _digest(meshes: dict) -> str:
    h = hashlib.sha256()
    for key in ("stems", "roots", "logs"):
        for v, f in meshes[key]:
            h.update(v.tobytes())
            h.update(f.tobytes())
    for arr in (*meshes["terrain"], *meshes["shrub_spheres"]):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def forest():
    return generate_forest(ForestConfig(seed=5, size_x=20, size_y=20, density_per_ha=600))


def test_same_seed_same_geometry(forest):
    again = generate_forest(ForestConfig(seed=5, size_x=20, size_y=20, density_per_ha=600))
    assert _digest(forest_meshes(forest)) == _digest(forest_meshes(again))
    other = generate_forest(ForestConfig(seed=6, size_x=20, size_y=20, density_per_ha=600))
    assert _digest(forest_meshes(forest)) != _digest(forest_meshes(other))


def test_breast_height_ring_matches_ground_truth(forest):
    """The mesh is the LiDAR's ground truth surface: its 1.3 m ring must reproduce trees.csv."""
    n_seg = 32
    for t in forest.trees:
        v, _ = stem_mesh(t, bark_std=forest.config.bark_noise_std, seed=forest.config.seed, n_seg=n_seg)
        i = int(np.flatnonzero(np.isclose(_ring_heights(t.height), BREAST_HEIGHT))[0])
        ring = v[i * n_seg : (i + 1) * n_seg]
        assert np.allclose(ring[:, 2], t.z_base + BREAST_HEIGHT)
        cx, cy, r = fit_circle_geometric(ring[:, :2])
        assert abs(2 * r - t.dbh) < 0.001, (t.tree_id, 2 * r, t.dbh)
        assert np.hypot(cx - t.x_bh, cy - t.y_bh) < 0.001


def test_bark_noise_is_present_but_small(forest):
    t = forest.trees[0]
    clean, _ = stem_mesh(t, 0.0)
    rough, _ = stem_mesh(t, forest.config.bark_noise_std, forest.config.seed)
    d = np.linalg.norm(rough - clean, axis=1)
    assert 0.0005 < d.std() < 0.01 and d.max() < 0.03


def test_new_streams_leave_existing_stems_unchanged():
    base = dict(seed=9, size_x=20, size_y=20)
    a = generate_forest(ForestConfig(**base, max_roots_per_tree=0, microrelief_amp=0.0))
    b = generate_forest(ForestConfig(**base))
    for ta, tb in zip(a.trees, b.trees, strict=True):
        assert (ta.x, ta.y, ta.dbh, ta.height, ta.lean_deg) == (tb.x, tb.y, tb.dbh, tb.height, tb.lean_deg)
        assert abs(ta.z_base - tb.z_base) < 0.05  # only micro-relief moves the base
    assert len(a.logs) == len(b.logs) and len(a.shrubs) == len(b.shrubs)
    assert not a.roots and b.roots


def test_roots_are_partly_exposed_obstacles(forest):
    by_tree = {}
    for r in forest.roots:
        by_tree.setdefault(r.tree_id, []).append(r)
    assert all(3 <= len(v) <= forest.config.max_roots_per_tree for v in by_tree.values())
    m = forest_meshes(forest)
    for (v, f), r in zip(m["roots"], forest.roots):
        ground = forest.terrain.height(v[:, 0], v[:, 1])
        exposed = (v[:, 2] - ground).max()
        assert 0.2 * r.diameter < exposed < 0.6 * r.diameter
        assert f.max() < len(v)


def test_shrub_spheres_stay_inside_their_shrub(forest):
    for i, s in enumerate(forest.shrubs):
        c, r = shrub_spheres(s, forest.terrain, forest.config.seed, i)
        assert len(c) >= 12 and r.min() >= 0.04 and r.max() <= 0.12
        z0 = forest.terrain.height(s.x, s.y) + s.height / 2
        u = np.column_stack([(c[:, 0] - s.x) / s.radius, (c[:, 1] - s.y) / s.radius, (c[:, 2] - z0) / (s.height / 2)])
        assert np.linalg.norm(u, axis=1).max() <= 1.0 + 1e-9


def test_thin_tube_is_closed_and_spans_its_axis():
    from forestgen.meshes import thin_tube

    p0, p1 = np.array([0.0, 0.0, 0.0]), np.array([0.3, 0.1, 1.0])
    v, f = thin_tube(p0, p1, 0.02, 0.005)
    # every edge shared by exactly two triangles -> watertight
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    s = (v - p0) @ d
    assert abs(s.min()) < 1e-9 and abs(s.max() - np.linalg.norm(p1 - p0)) < 1e-9


def test_clutter_meshes_and_leaves_are_generated():
    from forestgen import ForestConfig, generate_forest

    f = generate_forest(ForestConfig(seed=3, size_x=15, size_y=15, saplings_per_ha=3000, branches_per_tree=2))
    m = forest_meshes(f)
    assert len(m["saplings"]) == len(f.saplings) and len(m["branches"]) == len(f.branches)
    plain = forest_meshes(generate_forest(ForestConfig(seed=3, size_x=15, size_y=15)))
    assert len(m["shrub_spheres"][0]) > len(plain["shrub_spheres"][0])  # sapling crowns add leaves
