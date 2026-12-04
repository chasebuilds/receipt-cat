"""Metrics, the held-out evaluation and the active-learning curve."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .categories import KEYS
from .classifier import Classifier, split_indices
from .features import Vectorizer
from .generate import generate
from .model import SoftmaxRegression, fit_temperature, nll, softmax
from .normalize import merchant_key
from .txn import Txn


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(y == p)) if len(y) else 0.0


def confusion(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    m = np.zeros((k, k), dtype=np.int64)
    np.add.at(m, (y, p), 1)
    return m


def macro_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    """Mean F1 over the classes that appear in y or p."""
    m = confusion(y, p, k)
    tp = np.diag(m).astype(float)
    prec = np.divide(tp, m.sum(axis=0), out=np.zeros(k), where=m.sum(axis=0) > 0)
    rec = np.divide(tp, m.sum(axis=1), out=np.zeros(k), where=m.sum(axis=1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    present = (m.sum(axis=0) + m.sum(axis=1)) > 0
    return float(f1[present].mean()) if present.any() else 0.0


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of the top-class confidence, equal-width bins."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            total += mask.mean() * abs(conf[mask].mean() - correct[mask].mean())
    return float(total)


@dataclass
class Scores:
    name: str
    n: int
    accuracy: float
    macro_f1: float
    ece_raw: float | None = None
    ece_cal: float | None = None
    nll_raw: float | None = None
    nll_cal: float | None = None
    temperature: float | None = None
    seconds: float | None = None


def score_classifier(name: str, clf: Classifier, test: list[Txn], seconds: float) -> tuple[Scores, np.ndarray]:
    y = clf.encode([t.category for t in test])
    X = clf.vectorizer.transform(test)
    logits = clf.model.logits(X)
    T = clf.model.temperature
    p = logits.argmax(axis=1)
    k = len(clf.classes)
    return Scores(name, len(test), accuracy(y, p), macro_f1(y, p, k), ece(softmax(logits), y),
                  ece(softmax(logits / T), y), nll(logits, y), nll(logits, y, T), T, seconds), confusion(y, p, k)


def merchant_disjoint_split(txns: list[Txn], frac: float, seed: int) -> tuple[list[Txn], list[Txn]]:
    keys = sorted({merchant_key(t.description) for t in txns})
    rng = np.random.default_rng(seed)
    held = set(rng.choice(keys, size=max(1, int(len(keys) * frac)), replace=False).tolist())
    train = [t for t in txns if merchant_key(t.description) not in held]
    test = [t for t in txns if merchant_key(t.description) in held]
    return train, test


def sklearn_baseline(train: list[Txn], test: list[Txn], l2: float, classes=KEYS) -> Scores | None:
    """sklearn LogisticRegression on the same features, if scikit-learn is installed."""
    try:
        from scipy.sparse import csr_matrix
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        return None
    idx = {c: i for i, c in enumerate(classes)}
    vec = Vectorizer().fit(train)

    def mat(ts):
        m = vec.transform(ts)
        return csr_matrix((m.data, m.indices, m.indptr), shape=m.shape)

    ytr = np.array([idx[t.category] for t in train])
    yte = np.array([idx[t.category] for t in test])
    t0 = time.perf_counter()
    lr = LogisticRegression(C=1.0 / (l2 * len(train)), max_iter=2000)
    lr.fit(mat(train), ytr)
    secs = time.perf_counter() - t0
    proba = np.zeros((len(test), len(classes)))
    proba[:, lr.classes_] = lr.predict_proba(mat(test))
    p = proba.argmax(axis=1)
    return Scores("sklearn LogisticRegression (same features)", len(test), accuracy(yte, p),
                  macro_f1(yte, p, len(classes)), ece(proba, yte), None, None, None, None, secs)


def majority_baseline(train: list[Txn], test: list[Txn]) -> Scores:
    idx = {c: i for i, c in enumerate(KEYS)}
    top = max(set(t.category for t in train), key=[t.category for t in train].count)
    y = np.array([idx[t.category] for t in test])
    p = np.full(len(test), idx[top])
    return Scores(f"majority class ({top})", len(test), accuracy(y, p), macro_f1(y, p, len(KEYS)))


def learning_curve(pool: list[Txn], test: list[Txn], strategy: str, seed: int, start: int = 20, step: int = 20,
                   budget: int = 400, l2: float = 1e-4, max_iter: int = 150) -> list[tuple[int, float]]:
    """Simulated labeling: start with `start` random labels, then add `step` per round chosen by
    `strategy` ("uncertainty" = lowest top-class probability, or "random"), retrain, score on test."""
    idx = {c: i for i, c in enumerate(KEYS)}
    vec = Vectorizer().fit(pool)
    Xp, Xt = vec.transform(pool), vec.transform(test)
    yp = np.array([idx[t.category] for t in pool])
    yt = np.array([idx[t.category] for t in test])
    rng = np.random.default_rng(seed)
    labeled = list(rng.choice(len(pool), size=start, replace=False))
    curve = []
    model = SoftmaxRegression(len(KEYS), l2=l2, max_iter=max_iter)
    while True:
        lab = np.array(labeled)
        model.fit(Xp.rows(lab), yp[lab])
        curve.append((len(labeled), accuracy(yt, model.predict(Xt))))
        if len(labeled) >= budget:
            return curve
        rest = np.setdiff1d(np.arange(len(pool)), lab)
        if strategy == "uncertainty":
            conf = softmax(model.logits(Xp.rows(rest))).max(axis=1)
            pick = rest[np.argsort(conf, kind="stable")[:step]]
        else:
            pick = rng.choice(rest, size=step, replace=False)
        labeled.extend(int(i) for i in pick)


def labels_to_reach(curve: list[tuple[float, float]], target: float) -> int | None:
    return next((int(n) for n, a in curve if a >= target), None)


def run_eval(seed: int = 7, months: int = 36, l2: float = 1e-4, repeats: int = 3, budget: int = 400,
             log: Callable[[str], None] = print) -> dict:
    t_start = time.perf_counter()
    data = generate(months=months, seed=seed)
    log(f"generated {len(data)} synthetic transactions ({months} months, seed {seed})")
    out: dict = {"n": len(data), "months": months, "seed": seed, "l2": l2}

    # Split A: random rows.
    tr_idx, te_idx = split_indices(len(data), 0.25, seed)
    train, test = [data[i] for i in tr_idx], [data[i] for i in te_idx]
    t0 = time.perf_counter()
    clf = Classifier(l2=l2).fit(train, [t.category for t in train], seed=seed)
    secs = time.perf_counter() - t0
    s_rand, conf_rand = score_classifier("receipt-cat (numpy L-BFGS)", clf, test, secs)
    log(f"random split: acc {s_rand.accuracy:.3f}, macro-F1 {s_rand.macro_f1:.3f}")
    out["random"] = {"ours": s_rand, "majority": majority_baseline(train, test),
                     "sklearn": sklearn_baseline(train, test, l2), "confusion": conf_rand,
                     "n_train": len(train), "optimizer": clf.model.info}

    # Split B: merchants never seen in training.
    tr_b, te_b = merchant_disjoint_split(data, 0.25, seed)
    t0 = time.perf_counter()
    clf_b = Classifier(l2=l2).fit(tr_b, [t.category for t in tr_b], seed=seed)
    s_m, _ = score_classifier("receipt-cat (numpy L-BFGS)", clf_b, te_b, time.perf_counter() - t0)
    log(f"unseen-merchant split: acc {s_m.accuracy:.3f}, macro-F1 {s_m.macro_f1:.3f}")
    out["merchant"] = {"ours": s_m, "majority": majority_baseline(tr_b, te_b),
                       "sklearn": sklearn_baseline(tr_b, te_b, l2), "n_train": len(tr_b)}

    # Active learning: uncertainty vs random sampling on the random split's training rows.
    curves = {}
    for strat in ("uncertainty", "random"):
        runs = [learning_curve(train, test, strat, seed + r, budget=budget, l2=l2) for r in range(repeats)]
        ns = [n for n, _ in runs[0]]
        curves[strat] = [(n, float(np.mean([run[i][1] for run in runs]))) for i, n in enumerate(ns)]
        log(f"learning curve ({strat}): {curves[strat][-1][1]:.3f} at {ns[-1]} labels")
    out["curves"] = curves
    full = s_rand.accuracy
    out["targets"] = {}
    for target in (0.80, 0.90, round(full - 0.02, 3)):
        out["targets"][target] = {s: labels_to_reach(curves[s], target) for s in curves}
    out["seconds"] = time.perf_counter() - t_start
    return out


def _f(v, pct=False) -> str:
    if v is None:
        return "n/a"
    return f"{v * 100:.1f}%" if pct else f"{v:.3f}"


def to_markdown(res: dict) -> str:
    lines = [
        "# Evaluation",
        "",
        "Produced by `receipt-cat eval` "
        f"(seed {res['seed']}, {res['months']} months, {res['n']} transactions, L2 {res['l2']}).",
        "",
        "**Read this first.** Every number below comes from synthetic data made by this project's own generator, "
        "and the same author wrote both the generator and the model. The generator's merchants follow word "
        "patterns the features can pick up, so these scores say the pipeline works end to end; they do not "
        "predict accuracy on a real bank feed. The generator includes 2% label noise and some merchants whose "
        "category depends on the purchase, so 100% is not reachable.",
        "",
    ]
    for key, title in (("random", "Held-out rows (random 25% split)"),
                       ("merchant", "Held-out merchants (25% of merchants never seen in training)")):
        block = res[key]
        lines += [f"## {title}", "", f"Train rows: {block['n_train']}, test rows: {block['ours'].n}.", "",
                  "| Model | Accuracy | Macro-F1 | ECE before T | ECE after T | NLL before | NLL after | T "
                  "| Fit time |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name in ("ours", "sklearn", "majority"):
            s = block[name]
            if s is None:
                lines.append("| sklearn LogisticRegression | not run (scikit-learn not installed) | | | | | | | |")
                continue
            lines.append(f"| {s.name} | {_f(s.accuracy, True)} | {_f(s.macro_f1)} | {_f(s.ece_raw)} | "
                         f"{_f(s.ece_cal)} | {_f(s.nll_raw)} | {_f(s.nll_cal)} | {_f(s.temperature)} | "
                         f"{'n/a' if s.seconds is None else f'{s.seconds:.2f}s'} |")
        lines.append("")
    lines += [
        "ECE is the expected calibration error of the top-class confidence (15 equal-width bins); lower is better. "
        "T is the temperature fitted on a 20% calibration split carved out of the training rows, never the test "
        "rows. The sklearn baseline (if run) uses the same TF-IDF features and the same L2 strength, so it checks the "
        "optimizer, not the features; its ECE is shown without temperature scaling. receipt-cat fits on 80% of the "
        "training rows (the other 20% choose T) while sklearn fits on all of them, so the two can differ by a few "
        "points in either direction.",
        "",
        "On a single seed the gap between the two is noise-sized; the point of the row is that the from-scratch "
        "optimizer lands in the same place as a standard library.",
        "",
        "## Active learning: uncertainty sampling vs random sampling",
        "",
        "Start with 20 random labels from the training rows, then add 20 per round, chosen either as the rows "
        "with the lowest top-class probability (uncertainty) or at random. Retrain each round and score on the "
        "random-split test rows. Mean of 3 runs with different seeds.",
        "",
        "| Labels | Uncertainty | Random |",
        "|---|---|---|",
    ]
    for (n, a), (_, b) in zip(res["curves"]["uncertainty"], res["curves"]["random"], strict=True):
        if n in (20, 40, 60, 80, 100, 140, 200, 260, 300, 400) or n == res["curves"]["random"][-1][0]:
            lines.append(f"| {n} | {_f(a, True)} | {_f(b, True)} |")
    lines += ["", "Labels needed to reach a test accuracy:", "", "| Target | Uncertainty | Random |", "|---|---|---|"]
    for target, d in res["targets"].items():
        u, r = d["uncertainty"], d["random"]
        lines.append(f"| {target * 100:.1f}% | {u if u else 'not reached'} | {r if r else 'not reached'} |")
    lines += ["", f"The last target is the full-training-set accuracy minus 2 points. Total eval time: "
              f"{res['seconds']:.0f}s.", ""]
    return "\n".join(lines)


__all__ = ["accuracy", "macro_f1", "ece", "confusion", "run_eval", "to_markdown", "fit_temperature"]
