import numpy as np

from forestgen import Forest, ForestConfig, generate_forest, stem_semi_axes
from forestgen.generator import BREAST_HEIGHT


def test_same_seed_same_world(tmp_path):
    cfg = ForestConfig(seed=7, size_x=30, size_y=30)
    generate_forest(cfg).save(tmp_path / "a")
    generate_forest(cfg).save(tmp_path / "b")
    for f in ("trees.csv", "scene.json"):
        assert (tmp_path / "a" / f).read_text() == (tmp_path / "b" / f).read_text()


def test_round_trip(tmp_path):
    f = generate_forest(ForestConfig(seed=3, size_x=20, size_y=20))
    f.save(tmp_path)
    g = Forest.load(tmp_path)
    assert len(g.trees) == len(f.trees)
    assert np.allclose([t.dbh for t in g.trees], [t.dbh for t in f.trees], atol=1e-5)


def test_constraints():
    cfg = ForestConfig(seed=1, size_x=40, size_y=40, density_per_ha=600)
    f = generate_forest(cfg)
    xy = np.array([[t.x, t.y] for t in f.trees])
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(len(xy)) * 1e9
    assert d.min() >= cfg.min_spacing
    dbh = np.array([t.dbh for t in f.trees])
    assert dbh.min() >= cfg.dbh_min and dbh.max() <= cfg.dbh_max
    assert abs(len(f.trees) - 600 * 0.16) <= 2
    for t in f.trees:
        assert np.isclose(t.z_base, f.terrain.height(t.x, t.y))
        a, b = stem_semi_axes(t, BREAST_HEIGHT)
        assert np.isclose(a + b, t.dbh)
