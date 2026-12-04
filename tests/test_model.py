import numpy as np

from receipt_cat.features import CSR
from receipt_cat.model import SoftmaxRegression, fit_temperature, lbfgs, nll, softmax


def _toy(n=60, f=7, k=4, seed=0, density=0.5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, f)) * (rng.random((n, f)) < density)
    y = rng.integers(0, k, size=n)
    return X, y


def test_csr_products_match_dense():
    X, _ = _toy(n=30, f=9, density=0.3)
    X[4] = 0  # an empty row
    S = CSR.from_dense(X)
    W = np.random.default_rng(1).normal(size=(9, 3))
    G = np.random.default_rng(2).normal(size=(30, 3))
    assert np.allclose(S.dot(W), X @ W)
    assert np.allclose(S.tdot(G), X.T @ G)
    assert np.allclose(S.rows([3, 4, 0]).toarray(), X[[3, 4, 0]])


def test_gradient_matches_finite_differences():
    X, y = _toy()
    m = SoftmaxRegression(4, l2=0.05)
    theta = np.random.default_rng(3).normal(scale=0.3, size=7 * 4 + 4)
    w = np.random.default_rng(4).random(len(y)) + 0.5
    for Xm in (X, CSR.from_dense(X)):
        _, g = m.loss_grad(theta, Xm, y, w)
        eps = 1e-6
        num = np.zeros_like(theta)
        for i in range(len(theta)):
            e = np.zeros_like(theta)
            e[i] = eps
            num[i] = (m.loss_grad(theta + e, Xm, y, w)[0] - m.loss_grad(theta - e, Xm, y, w)[0]) / (2 * eps)
        assert np.max(np.abs(num - g)) < 1e-7


def test_lbfgs_solves_a_quadratic():
    A = np.array([[3.0, 0.5], [0.5, 1.0]])
    b = np.array([1.0, -2.0])
    x, info = lbfgs(lambda x: (0.5 * x @ A @ x - b @ x, A @ x - b), np.zeros(2), gtol=1e-10, ftol=0)
    assert np.allclose(x, np.linalg.solve(A, b), atol=1e-6)
    assert info["iterations"] < 30


def test_high_accuracy_on_separable_toy_set():
    rng = np.random.default_rng(5)
    centers = np.eye(4) * 6
    y = rng.integers(0, 4, size=400)
    X = centers[y] + rng.normal(size=(400, 4))
    m = SoftmaxRegression(4, l2=1e-4).fit(X[:300], y[:300])
    assert (m.predict(X[300:]) == y[300:]).mean() >= 0.99
    p = m.predict_proba(X[300:])
    assert np.allclose(p.sum(axis=1), 1)


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(6)
    true_logits = rng.normal(size=(3000, 5)) * 1.5
    probs = softmax(true_logits)
    y = np.array([rng.choice(5, p=p) for p in probs])
    overconfident = true_logits * 3.0
    T = fit_temperature(overconfident, y)
    assert 2.5 < T < 3.5
    assert nll(overconfident, y, T) < nll(overconfident, y)


def test_unpenalized_bias_learns_class_prior():
    X = np.zeros((100, 3))
    y = np.array([0] * 80 + [1] * 20)
    m = SoftmaxRegression(2, l2=1.0).fit(X, y)
    assert abs(m.predict_proba(X[:1], calibrated=False)[0, 0] - 0.8) < 1e-4
