import numpy as np

from forest_inventory.evaluation import inventory_metrics, match_stems


def test_matching_and_counts():
    gt = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    gd = np.array([0.2, 0.3, 0.4])
    est = np.array([[0.1, 0.0], [5.0, 0.2], [20.0, 0.0]])  # 2 TP, 1 FP, 1 FN
    ed = np.array([0.22, 0.29, 0.5])
    assert sorted(match_stems(gt, gd, est)) == [(0, 0), (1, 1)]
    m = inventory_metrics(gt, gd, est, ed)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 1)
    assert np.isclose(m["dbh_bias_m"], (0.02 - 0.01) / 2)
    assert np.isclose(m["dbh_rmse_m"], np.sqrt((0.02**2 + 0.01**2) / 2))
    assert np.isclose(m["pos_rmse_m"], np.sqrt((0.1**2 + 0.2**2) / 2))


def test_one_to_one():
    gt = np.array([[0.0, 0.0]])
    est = np.array([[0.05, 0.0], [0.1, 0.0]])
    m = inventory_metrics(gt, [0.3], est, [0.3, 0.3])
    assert (m["tp"], m["fp"]) == (1, 1)


def test_empty_estimate():
    m = inventory_metrics(np.array([[0.0, 0.0]]), [0.3], np.empty((0, 2)), np.empty(0))
    assert m["recall"] == 0.0 and "dbh_rmse_m" not in m
