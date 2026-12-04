"""Text classifier: TF-IDF features + softmax regression + temperature scaling, saved as one .npz."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .categories import KEYS
from .features import Vectorizer
from .model import SoftmaxRegression, fit_temperature
from .txn import Txn


def split_indices(n: int, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle 0..n-1 with a seeded generator; return (rest, held_out) with held_out about frac * n."""
    perm = np.random.default_rng(seed).permutation(n)
    k = int(round(n * frac))
    return np.sort(perm[k:]), np.sort(perm[:k])


class Classifier:
    def __init__(self, classes: tuple[str, ...] = KEYS, l2: float = 1e-4, max_iter: int = 300, min_df: int = 2):
        self.classes = tuple(classes)
        self.index = {c: i for i, c in enumerate(self.classes)}
        self.vectorizer = Vectorizer(min_df=min_df)
        self.model = SoftmaxRegression(len(self.classes), l2=l2, max_iter=max_iter)
        self.meta: dict = {}

    def encode(self, labels: list[str]) -> np.ndarray:
        bad = sorted({lab for lab in labels if lab not in self.index})
        if bad:
            raise ValueError(f"unknown categories {bad}; expected one of {', '.join(self.classes)}")
        return np.array([self.index[lab] for lab in labels], dtype=np.int64)

    def fit(self, txns: list[Txn], labels: list[str], calib_frac: float = 0.2, seed: int = 0,
            unlabeled: list[Txn] | None = None) -> Classifier:
        """Fit on (1 - calib_frac) of the rows and pick the temperature on the held-out rest.

        `unlabeled` rows only widen the TF-IDF vocabulary (IDF is unsupervised).
        """
        y = self.encode(labels)
        self.vectorizer.fit(list(txns) + list(unlabeled or []))
        X = self.vectorizer.transform(txns)
        fit_idx, cal_idx = split_indices(len(txns), calib_frac, seed) if calib_frac > 0 and len(txns) >= 20 else \
            (np.arange(len(txns)), np.zeros(0, dtype=np.int64))
        self.model.fit(X.rows(fit_idx), y[fit_idx])
        if len(cal_idx):
            Xc = X.rows(cal_idx)
            logits = self.model.logits(Xc)
            self.model.temperature = fit_temperature(logits, y[cal_idx])
            pred = logits.argmax(axis=1)
            K = len(self.classes)
            conf = np.zeros((K, K), dtype=np.int64)
            np.add.at(conf, (y[cal_idx], pred), 1)
            self.meta["holdout_confusion"] = conf.tolist()
            self.meta["holdout_accuracy"] = float((pred == y[cal_idx]).mean())
        self.meta.update({"n_train": int(len(fit_idx)), "n_holdout": int(len(cal_idx)),
                          "temperature": self.model.temperature, "optimizer": self.model.info,
                          "n_features": self.vectorizer.n_features, "seed": seed})
        return self

    def predict_proba(self, txns: list[Txn], calibrated: bool = True) -> np.ndarray:
        if not txns:
            return np.zeros((0, len(self.classes)))
        return self.model.predict_proba(self.vectorizer.transform(txns), calibrated)

    def save(self, path: str | Path) -> None:
        if self.model.W is None:
            raise RuntimeError("model is not fitted")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            np.savez_compressed(
                fh, W=self.model.W, b=self.model.b, temperature=np.array(self.model.temperature),
                classes=np.array(self.classes, dtype=str), l2=np.array(self.model.l2),
                meta=np.array(json.dumps(self.meta)), **self.vectorizer.state())

    @classmethod
    def load(cls, path: str | Path) -> Classifier:
        with np.load(path, allow_pickle=False) as st:
            c = cls(tuple(str(x) for x in st["classes"]), l2=float(st["l2"]))
            c.vectorizer = Vectorizer.from_state(st)
            c.model.W, c.model.b = st["W"], st["b"]
            c.model.temperature = float(st["temperature"])
            c.meta = json.loads(str(st["meta"]))
        return c
