import numpy as np

from knr.metrics import auroc, bootstrap_auroc, two_stage_median_ci


def test_auroc_known_values():
    assert auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert auroc([0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) == 0.5           # ties count 1/2
    assert abs(auroc([3, 1, 2], [1, 0, 1]) - 1.0) < 1e-12
    assert abs(auroc([1, 3, 2], [1, 0, 1]) - 0.0) < 1e-12


def test_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    s = np.round(rng.normal(size=300), 1)          # many ties
    y = rng.integers(0, 2, size=300)
    assert abs(auroc(s, y) - roc_auroc_ref(s, y, roc_auc_score)) < 1e-12


def roc_auroc_ref(s, y, f):
    return float(f(y, s))


def test_bootstrap_auroc_ci_contains_point_and_is_seeded():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(100), np.zeros(100)]
    s = y + rng.normal(scale=1.0, size=200)
    p, lo, hi = bootstrap_auroc(s, y, n=300, seed=0)
    assert lo <= p <= hi
    assert bootstrap_auroc(s, y, n=300, seed=0) == (p, lo, hi)


def test_two_stage_median_ci():
    v = np.r_[np.full(10, 1.0), np.full(10, 3.0)]
    c = np.r_[np.zeros(10), np.ones(10)]
    m, lo, hi = two_stage_median_ci(v, c, n=500, seed=0)
    assert m == 2.0 and lo == 1.0 and hi == 3.0                       # cluster-level variation shows up
    m2, lo2, hi2 = two_stage_median_ci(np.full(20, 2.0), c, n=100, seed=0)
    assert (m2, lo2, hi2) == (2.0, 2.0, 2.0)
