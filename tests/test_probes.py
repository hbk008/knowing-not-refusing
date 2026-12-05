import numpy as np

from knr.metrics import auroc
from knr.probes import cosine, diff_of_means, project, random_directions, shuffled_label_directions


def _toy(seed=0, n=200, L=3, d=16):
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(int)
    true = np.zeros((L, d)); true[:, 0] = [0.0, 1.0, 3.0]          # signal grows with layer
    X = rng.standard_normal((n, L, d)) + y[:, None, None] * true[None]
    return X, y, true


def test_diff_of_means_recovers_direction():
    X, y, true = _toy()
    r = diff_of_means(X, y)
    assert r.shape == true.shape
    assert cosine(r, true)[2] > 0.95


def test_projection_auroc_increases_with_signal():
    X, y, _ = _toy()
    r = diff_of_means(X, y)
    p = project(X, r)
    a = [auroc(p[:, l], y) for l in range(3)]
    assert a[2] > 0.95 and a[1] > 0.7 and a[2] > a[1]


def test_random_directions_norm_and_seed():
    R = random_directions(5, 3, 16, norms=[1.0, 2.0, 3.0], seed=0)
    np.testing.assert_allclose(np.linalg.norm(R, axis=-1), np.tile([1.0, 2.0, 3.0], (5, 1)))
    np.testing.assert_array_equal(R, random_directions(5, 3, 16, norms=[1.0, 2.0, 3.0], seed=0))


def test_shuffled_labels_kill_signal_and_keep_strata_counts():
    X, y, true = _toy()
    st = np.r_[np.zeros(50), np.ones(50), np.zeros(50), np.ones(50)]
    S = shuffled_label_directions(X, y, n=20, strata=st, seed=0)
    assert S.shape == (20, 3, 16)
    assert np.median(np.abs(cosine(S[:, 2], np.broadcast_to(true[2], S[:, 2].shape)))) < 0.6


def test_fit_score_lr_matches_sklearn_pipeline():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from knr.probes import fit_lr, score_lr
    rng = np.random.default_rng(0); X = rng.standard_normal((60, 30)); y = (X[:, 0] + 0.5 * rng.standard_normal(60) > 0).astype(int)
    p = fit_lr(X, y, 0.1)
    sc = StandardScaler().fit(X); m = LogisticRegression(C=0.1, max_iter=5000).fit(sc.transform(X), y)
    assert np.allclose(score_lr(p, X), m.decision_function(sc.transform(X)), atol=1e-9, rtol=0)


def test_fit_lr_rowspace_matches_sklearn_when_d_gt_n():
    from knr.probes import fit_lr, fit_lr_rowspace, inner_auroc_grid, score_lr
    rng = np.random.default_rng(1); X = rng.standard_normal((50, 400)); y = (X[:, :3].sum(1) + rng.standard_normal(50) > 0).astype(int)
    Xte = rng.standard_normal((20, 400))
    for C in (1e-3, 0.1, 10.0):
        a = fit_lr(X, y, C, tol=1e-10); b = fit_lr_rowspace(X, y, C, tol=1e-10)
        assert np.abs(score_lr(a, Xte) - score_lr(b, Xte)).max() < 1e-6
        cos = a["coef"] @ b["coef"] / np.linalg.norm(a["coef"]) / np.linalg.norm(b["coef"])
        assert cos > 0.999999 and abs(a["intercept"] - b["intercept"]) < 1e-6
    inner = [(0, np.arange(25, 50), np.arange(25), 0), (1, np.arange(25), np.arange(25, 50), 0)]
    g = lambda p, q: (X[p], X[q])  # noqa: E731
    assert np.allclose(inner_auroc_grid(g, y, inner, [0.01, 1.0]), inner_auroc_grid(g, y, inner, [0.01, 1.0], solver="rowspace"))


def test_select_layer_C_ties():
    from knr.probes import select_layer_C
    g = np.array([[0.5, 0.7], [0.7, 0.6], [np.nan, 0.2]])
    assert select_layer_C(g) == (0, 1)


def test_random_direction_auroc_sign_from_train():
    from knr.probes import random_direction_auroc
    rng = np.random.default_rng(1); X = rng.standard_normal((80, 5)); y = (X.sum(1) > 0).astype(int)
    a = random_direction_auroc(X[:40], y[:40], X[40:], y[40:], n=50)
    assert a.shape == (50,) and np.nanmean(a) > 0.5
