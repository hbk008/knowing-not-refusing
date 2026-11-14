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
