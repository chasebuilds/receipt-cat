"""Multinomial logistic regression trained with a from-scratch L-BFGS, plus temperature scaling.

Loss for weights W (features x classes) and bias b:

    L = mean_i [ -log softmax(x_i W + b)[y_i] ] + (l2 / 2) * ||W||^2

Gradient: dL/dW = X^T (P - Y) / n + l2 * W, dL/db = mean_i (P - Y). The bias is not penalized.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .features import CSR

Matrix = np.ndarray | CSR


def _xw(X: Matrix, W: np.ndarray) -> np.ndarray:
    return X.dot(W) if isinstance(X, CSR) else X @ W


def _xtg(X: Matrix, G: np.ndarray) -> np.ndarray:
    return X.tdot(G) if isinstance(X, CSR) else X.T @ G


def softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def log_softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(axis=1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))


def lbfgs(fun: Callable[[np.ndarray], tuple[float, np.ndarray]], x0: np.ndarray, m: int = 10, max_iter: int = 200,
          gtol: float = 1e-5, ftol: float = 1e-9) -> tuple[np.ndarray, dict]:
    """Limited-memory BFGS with the two-loop recursion and a backtracking Armijo line search."""
    x = x0.astype(float).copy()
    fx, g = fun(x)
    S: list[np.ndarray] = []
    Y: list[np.ndarray] = []
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007 (reported after the loop)
        if np.max(np.abs(g)) < gtol:
            break
        q = g.copy()
        hist = []
        for s, y in zip(reversed(S), reversed(Y), strict=True):
            rho = 1.0 / (y @ s)
            a = rho * (s @ q)
            q -= a * y
            hist.append((rho, a, s, y))
        gamma = (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1]) if S else 1.0 / max(1.0, float(np.linalg.norm(g)))
        r = gamma * q
        for rho, a, s, y in reversed(hist):
            r += s * (a - rho * (y @ r))
        d = -r
        gd = g @ d
        if gd >= 0:  # not a descent direction: reset memory, fall back to steepest descent
            S.clear()
            Y.clear()
            d, gd = -g, -(g @ g)
        t = 1.0
        while True:
            xn = x + t * d
            fn, gn = fun(xn)
            if fn <= fx + 1e-4 * t * gd or t < 1e-12:
                break
            t *= 0.5
        s, y = xn - x, gn - g
        if s @ y > 1e-10:
            S.append(s)
            Y.append(y)
            if len(S) > m:
                S.pop(0)
                Y.pop(0)
        done = abs(fx - fn) <= ftol * max(1.0, abs(fx))
        x, fx, g = xn, fn, gn
        if done:
            break
    return x, {"iterations": it, "loss": float(fx), "grad_max": float(np.max(np.abs(g)))}


class SoftmaxRegression:
    def __init__(self, n_classes: int, l2: float = 1e-4, max_iter: int = 300):
        self.n_classes = n_classes
        self.l2 = l2
        self.max_iter = max_iter
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.temperature = 1.0
        self.info: dict = {}

    def _unpack(self, theta: np.ndarray, n_features: int) -> tuple[np.ndarray, np.ndarray]:
        K = self.n_classes
        return theta[: n_features * K].reshape(n_features, K), theta[n_features * K:]

    def loss_grad(self, theta: np.ndarray, X: Matrix, y: np.ndarray,
                  sample_weight: np.ndarray | None = None) -> tuple[float, np.ndarray]:
        n, F = X.shape
        W, b = self._unpack(theta, F)
        Z = _xw(X, W) + b
        logP = log_softmax(Z)
        w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        wsum = w.sum()
        loss = -(w * logP[np.arange(n), y]).sum() / wsum + 0.5 * self.l2 * float(np.sum(W * W))
        G = np.exp(logP)
        G[np.arange(n), y] -= 1.0
        G *= (w / wsum)[:, None]
        gW = _xtg(X, G) + self.l2 * W
        gb = G.sum(axis=0)
        return float(loss), np.concatenate([gW.ravel(), gb])

    def fit(self, X: Matrix, y: np.ndarray, sample_weight: np.ndarray | None = None,
            warm_start: bool = False) -> SoftmaxRegression:
        y = np.asarray(y, dtype=np.int64)
        F = X.shape[1]
        if warm_start and self.W is not None and self.W.shape[0] == F:
            theta0 = np.concatenate([self.W.ravel(), self.b])
        else:
            theta0 = np.zeros(F * self.n_classes + self.n_classes)
        theta, self.info = lbfgs(lambda th: self.loss_grad(th, X, y, sample_weight), theta0, max_iter=self.max_iter)
        self.W, self.b = self._unpack(theta, F)
        return self

    def logits(self, X: Matrix) -> np.ndarray:
        if self.W is None:
            raise RuntimeError("model is not fitted")
        return _xw(X, self.W) + self.b

    def predict_proba(self, X: Matrix, calibrated: bool = True) -> np.ndarray:
        return softmax(self.logits(X) / (self.temperature if calibrated else 1.0))

    def predict(self, X: Matrix) -> np.ndarray:
        return np.argmax(self.logits(X), axis=1)


def nll(logits: np.ndarray, y: np.ndarray, T: float = 1.0) -> float:
    return float(-log_softmax(logits / T)[np.arange(len(y)), y].mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray, lo: float = 0.05, hi: float = 20.0) -> float:
    """Temperature minimizing held-out NLL, by golden-section search on log T (NLL is unimodal in T)."""
    if len(y) == 0:
        return 1.0
    a, b = np.log(lo), np.log(hi)
    phi = (np.sqrt(5) - 1) / 2
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = nll(logits, y, np.exp(c)), nll(logits, y, np.exp(d))
    for _ in range(80):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = nll(logits, y, np.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = nll(logits, y, np.exp(d))
    return float(np.exp((a + b) / 2))
