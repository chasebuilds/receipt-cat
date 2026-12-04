"""TF-IDF features over word tokens and character n-grams, stored as a small CSR matrix.

Two blocks, each L2-normalized and then concatenated:

* words: tokens from the raw descriptor (prefixes like ACH or TRANSFER carry signal),
  merchant word bigrams, and coarse amount, sign and day-of-month tokens;
* chars: 3 to 5 character n-grams of each cleaned merchant word, padded with spaces,
  so an unseen "Juniper Bakery" still shares "BAKER" with a known "Golden Bakery".

The matrix is kept sparse (indptr / indices / data) so a few thousand rows with tens of
thousands of features stay a few megabytes; numpy alone does the products.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .normalize import clean_descriptor
from .txn import Txn

_WORD = re.compile(r"[A-Z][A-Z&']+")


@dataclass
class CSR:
    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray
    shape: tuple[int, int]
    _csc: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    @classmethod
    def from_dense(cls, X: np.ndarray) -> CSR:
        X = np.asarray(X, dtype=float)
        rows, cols = np.nonzero(X)
        indptr = np.zeros(X.shape[0] + 1, dtype=np.int64)
        np.add.at(indptr, rows + 1, 1)
        return cls(np.cumsum(indptr), cols.astype(np.int64), X[rows, cols], X.shape)

    def __len__(self) -> int:
        return self.shape[0]

    def rows(self, idx) -> CSR:
        idx = np.asarray(idx, dtype=np.int64)
        starts, ends = self.indptr[idx], self.indptr[idx + 1]
        lens = ends - starts
        take = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends, strict=True)]) if len(idx) else \
            np.zeros(0, dtype=np.int64)
        indptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        return CSR(indptr, self.indices[take], self.data[take], (len(idx), self.shape[1]))

    def toarray(self) -> np.ndarray:
        out = np.zeros(self.shape)
        r = np.repeat(np.arange(self.shape[0]), np.diff(self.indptr))
        out[r, self.indices] = self.data
        return out

    def dot(self, W: np.ndarray) -> np.ndarray:
        """X @ W for a dense W of shape (n_features, k)."""
        out = np.zeros((self.shape[0], W.shape[1]))
        if self.data.size == 0:
            return out
        contrib = self.data[:, None] * W[self.indices]
        nz = np.diff(self.indptr) > 0
        out[nz] = np.add.reduceat(contrib, self.indptr[:-1][nz], axis=0)
        return out

    def tdot(self, G: np.ndarray) -> np.ndarray:
        """X.T @ G for a dense G of shape (n_rows, k)."""
        out = np.zeros((self.shape[1], G.shape[1]))
        if self.data.size == 0:
            return out
        if self._csc is None:
            perm = np.argsort(self.indices, kind="stable")
            cols = self.indices[perm]
            starts = np.flatnonzero(np.r_[True, cols[1:] != cols[:-1]])
            self._csc = (perm, cols[starts], starts)
        perm, ucols, starts = self._csc
        rows = np.repeat(np.arange(self.shape[0]), np.diff(self.indptr))[perm]
        contrib = self.data[perm][:, None] * G[rows]
        out[ucols] = np.add.reduceat(contrib, starts, axis=0)
        return out


def word_tokens(t: Txn) -> list[str]:
    raw = t.description.upper()
    merchant = clean_descriptor(t.description)
    toks = _WORD.findall(raw)
    mw = _WORD.findall(merchant)
    toks += [f"{a}_{b}" for a, b in zip(mw, mw[1:], strict=False)]
    a = abs(t.amount)
    toks.append("__POS" if t.amount > 0 else "__NEG")
    toks.append(f"__AMT{min(int(math.log2(a + 1)), 14)}")
    toks.append(f"__AMT{min(int(math.log2(a + 1)), 14)}{'P' if t.amount > 0 else 'N'}")
    if a >= 1 and abs(a - round(a)) < 1e-9:
        toks.append("__ROUND")
    toks.append(f"__DOM{min(t.date.day // 8, 3)}")
    return toks


def char_tokens(t: Txn, lo: int = 3, hi: int = 5) -> list[str]:
    out = []
    for w in clean_descriptor(t.description).split():
        w = f" {w} "
        for n in range(lo, hi + 1):
            out.extend(w[i:i + n] for i in range(max(len(w) - n + 1, 0)))
    return out


class Vectorizer:
    """Sublinear TF-IDF with smoothed IDF, fitted separately for the word and character blocks."""

    def __init__(self, min_df: int = 2, max_features: int = 30000):
        self.min_df = min_df
        self.max_features = max_features
        self.vocab: list[dict[str, int]] = [{}, {}]
        self.idf: list[np.ndarray] = [np.zeros(0), np.zeros(0)]

    @property
    def n_features(self) -> int:
        return len(self.vocab[0]) + len(self.vocab[1])

    @staticmethod
    def _docs(txns: list[Txn]) -> list[list[list[str]]]:
        return [[word_tokens(t) for t in txns], [char_tokens(t) for t in txns]]

    def fit(self, txns: list[Txn]) -> Vectorizer:
        blocks = self._docs(txns)
        n = len(txns)
        for b, docs in enumerate(blocks):
            df = Counter(tok for d in docs for tok in set(d))
            keep = sorted((tok for tok, c in df.items() if c >= self.min_df), key=lambda k: (-df[k], k))
            keep = sorted(keep[: self.max_features // 2])
            self.vocab[b] = {tok: i for i, tok in enumerate(keep)}
            self.idf[b] = np.array([math.log((1 + n) / (1 + df[tok])) + 1.0 for tok in keep])
        return self

    def transform(self, txns: list[Txn]) -> CSR:
        blocks = self._docs(txns)
        offset = len(self.vocab[0])
        indptr, indices, data = [0], [], []
        for r in range(len(txns)):
            row_idx, row_val = [], []
            for b in (0, 1):
                counts = Counter(tok for tok in blocks[b][r] if tok in self.vocab[b])
                if not counts:
                    continue
                idx = np.array([self.vocab[b][tok] for tok in counts])
                val = (1.0 + np.log(np.array(list(counts.values()), dtype=float))) * self.idf[b][idx]
                val /= np.linalg.norm(val) * math.sqrt(2)
                row_idx.append(idx + (offset if b else 0))
                row_val.append(val)
            if row_idx:
                ii = np.concatenate(row_idx)
                order = np.argsort(ii)
                indices.append(ii[order])
                data.append(np.concatenate(row_val)[order])
                indptr.append(indptr[-1] + len(ii))
            else:
                indptr.append(indptr[-1])

        def cat(xs, dt):
            return np.concatenate(xs).astype(dt) if xs else np.zeros(0, dtype=dt)

        return CSR(np.array(indptr, dtype=np.int64), cat(indices, np.int64), cat(data, float),
                   (len(txns), self.n_features))

    def fit_transform(self, txns: list[Txn]) -> CSR:
        return self.fit(txns).transform(txns)

    def state(self) -> dict[str, np.ndarray]:
        return {
            "vocab_word": np.array(sorted(self.vocab[0], key=self.vocab[0].get), dtype=str),
            "vocab_char": np.array(sorted(self.vocab[1], key=self.vocab[1].get), dtype=str),
            "idf_word": self.idf[0], "idf_char": self.idf[1],
        }

    @classmethod
    def from_state(cls, st) -> Vectorizer:
        v = cls()
        v.vocab = [{str(t): i for i, t in enumerate(st[key])} for key in ("vocab_word", "vocab_char")]
        v.idf = [np.asarray(st["idf_word"], dtype=float), np.asarray(st["idf_char"], dtype=float)]
        return v
