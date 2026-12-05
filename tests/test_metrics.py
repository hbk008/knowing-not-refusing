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


def test_cluster_bootstrap_auroc_point_and_ci():
    import numpy as np
    from knr.metrics import cluster_bootstrap_auroc
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 50); s = y + rng.normal(0, 1, 100); g = np.repeat(np.arange(25), 4)
    p, lo, hi, nv = cluster_bootstrap_auroc(s, y, g, n=500, seed=0)
    assert lo < p < hi and nv == 500 and 0.6 < p < 0.95


def test_cluster_bootstrap_resamples_whole_clusters():
    import numpy as np
    from knr.metrics import cluster_bootstrap
    g = np.array([0, 0, 1, 1, 1])
    sizes = []
    cluster_bootstrap(lambda i: sizes.append(len(i)) or 0.0, g, n=50, seed=1)
    assert set(sizes[:-1]) <= {4, 5, 6}          # 2 clusters of sizes 2/3 drawn twice


def test_fleiss_kappa_known_values():
    import numpy as np
    from knr.metrics import fleiss_kappa
    perfect = [["a", "a", "a"], ["b", "b", "b"], ["a", "a", "a"], ["b", "b", "b"]]
    assert abs(fleiss_kappa(perfect) - 1.0) < 1e-12
    # Fleiss (1971)-style toy: 2 raters, equal to Scott's pi; check against direct formula
    r = np.array([["x", "x"], ["x", "y"], ["y", "y"], ["y", "y"], ["x", "x"]])
    po = np.mean(r[:, 0] == r[:, 1]); p = np.mean(r == "x"); pe = p ** 2 + (1 - p) ** 2
    assert abs(fleiss_kappa(r) - (po - pe) / (1 - pe)) < 1e-12


def test_auroc_columns_and_paired_bootstrap():
    from knr.metrics import auroc, auroc_columns, cluster_resamples, paired_auroc_bootstrap
    rng = np.random.default_rng(0); y = np.r_[np.zeros(20), np.ones(20)].astype(int)
    S = np.c_[rng.standard_normal(40) + y, rng.standard_normal(40)]
    a = auroc_columns(S, y)
    assert np.isclose(a[0], auroc(S[:, 0], y)) and np.isclose(a[1], auroc(S[:, 1], y))
    R = cluster_resamples(np.repeat(np.arange(20), 2), n=50, seed=0)
    assert all(len(r) == 40 for r in R)
    p, B = paired_auroc_bootstrap(S, y, R)
    assert B.shape == (50, 2) and np.allclose(p, a)


def test_conformal_threshold_rank_and_coverage():
    from knr.metrics import conformal_threshold
    s = np.arange(1, 20)                          # n = 19: rank ceil(20*0.95) = 19 -> 19
    assert conformal_threshold(s, 0.05) == 19.0
    assert conformal_threshold(np.arange(1, 10), 0.05) == float("inf")   # n = 9: rank 10 > 9
    assert conformal_threshold(np.arange(1, 41), 0.10) == 37.0            # ceil(41*0.9) = 37
    rng = np.random.default_rng(0); fpr = []
    for _ in range(2000):                          # exchangeable negatives: realised FPR <= alpha on average
        cal, test = rng.standard_normal(40), rng.standard_normal(200)
        fpr.append(np.mean(test > conformal_threshold(cal, 0.05)))
    assert np.mean(fpr) <= 0.05 + 0.005


def test_group_conformal_threshold():
    from knr.metrics import conformal_threshold, group_conformal_threshold
    s = np.array([0.1, 0.9, 0.3, 0.5, 2.0, 1.5]); g = np.array(["a", "a", "b", "b", "c", "c"])   # maxima 0.9, 0.5, 2.0
    # G = 3, alpha 0.2: rank ceil(4 * 0.8) = 4 > 3 -> inf; alpha 0.25: rank 3 -> max group score
    assert group_conformal_threshold(s, g, 0.2) == float("inf")
    assert group_conformal_threshold(s, g, 0.25) == 2.0
    assert group_conformal_threshold(s, g, 0.1) == float("inf")
    # G = 4, alpha 0.2: rank ceil(5 * 0.8) = 4 -> largest of 4 maxima
    g4 = np.array(["a", "a", "b", "b", "c", "d"])
    assert group_conformal_threshold(s, g4, 0.2) == 2.0
    # one item per group reduces to item-level conformal
    rng = np.random.default_rng(0); x = rng.standard_normal(40)
    for a in (0.05, 0.10, 0.2):
        assert group_conformal_threshold(x, np.arange(40), a) == conformal_threshold(x, a)
    # coverage at the group level: new group's items falsely alarmed <= alpha on average
    fpr = []
    for _ in range(2000):
        cal = rng.standard_normal((9, 5)) + rng.standard_normal((9, 1))     # 9 groups x 5 items, group shift
        t = group_conformal_threshold(cal.ravel(), np.repeat(np.arange(9), 5), 0.2)
        new = rng.standard_normal(5) + rng.standard_normal()
        fpr.append(np.mean(new > t))
    assert np.mean(fpr) <= 0.2 + 0.01


def test_rate_bootstrap():
    from knr.metrics import cluster_resamples, rate_bootstrap
    a = np.array([1, 0, 1, 1, 0, 0]); m = np.array([1, 1, 1, 0, 0, 0], bool)
    p, B = rate_bootstrap(a, m, cluster_resamples(np.arange(6), n=20, seed=0))
    assert abs(p - 2 / 3) < 1e-12 and B.shape == (20,)
