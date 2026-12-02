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


def test_clutter_is_off_by_default_and_does_not_change_the_plot():
    from forestgen import ForestConfig, generate_forest

    base = generate_forest(ForestConfig(seed=7, size_x=20, size_y=20))
    cl = generate_forest(ForestConfig(seed=7, size_x=20, size_y=20, saplings_per_ha=3000, branches_per_tree=3))
    assert not base.saplings and not base.branches
    assert cl.saplings and cl.branches
    assert [(t.x, t.y, t.dbh) for t in base.trees] == [(t.x, t.y, t.dbh) for t in cl.trees]
    assert [(s.x, s.y) for s in base.shrubs] == [(s.x, s.y) for s in cl.shrubs]


def test_saplings_stay_clear_of_stems_and_below_inventory_size():
    import numpy as np

    from forestgen import ForestConfig, generate_forest

    f = generate_forest(ForestConfig(seed=8, size_x=25, size_y=25, density_per_ha=800, saplings_per_ha=4000))
    txy = np.array([[t.x, t.y] for t in f.trees])
    tr = np.array([t.dbh / 2 for t in f.trees])
    for sp in f.saplings:
        assert sp.diameter < 0.05
        assert np.min(np.hypot(*(txy - [sp.x, sp.y]).T) - tr) >= sp.diameter / 2 + 0.03 - 1e-9
    near = np.array([np.min(np.hypot(*(txy - [sp.x, sp.y]).T) - tr) for sp in f.saplings])
    assert np.mean(near < 2.0) > 0.3  # regrowth gathers around trees


def test_branches_start_at_the_stem_surface(tmp_path):
    import numpy as np

    from forestgen import Forest, ForestConfig, generate_forest
    from forestgen.generator import branch_axis, stem_center

    f = generate_forest(ForestConfig(seed=9, size_x=20, size_y=20, branches_per_tree=3))
    trees = {t.tree_id: t for t in f.trees}
    for b in f.branches:
        t = trees[b.tree_id]
        p0, p1 = branch_axis(b, t)
        cx, cy = stem_center(t, b.h)
        r0 = np.hypot(p0[0] - cx, p0[1] - cy)
        assert 0.8 * t.dbh / 2 * 0.8 < r0 < t.dbh / 2 * 1.5
        assert abs(np.linalg.norm(p1 - p0) - b.length) < 1e-9
        assert 0.8 - 1e-9 <= b.h <= 3.0 + 1e-9
    f.save(tmp_path / "f")
    g = Forest.load(tmp_path / "f")
    assert g.saplings == f.saplings and g.branches == f.branches
