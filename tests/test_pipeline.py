import re

import numpy as np
import pytest

from receipt_cat.categories import KEYS
from receipt_cat.classifier import Classifier
from receipt_cat.cli import main
from receipt_cat.evaluate import ece, learning_curve, macro_f1
from receipt_cat.generate import generate
from receipt_cat.pipeline import categorize, review_queue
from receipt_cat.recurring import detect_recurring
from receipt_cat.report import render_report


@pytest.fixture(scope="module")
def data():
    return generate(months=12, seed=3)


@pytest.fixture(scope="module")
def clf(data):
    return Classifier(max_iter=120).fit(data, [t.category for t in data], seed=0)


def test_generator_is_deterministic_and_realistic(data):
    again = generate(months=12, seed=3)
    assert [(t.id, t.date, t.description, t.amount, t.category) for t in data] == \
        [(t.id, t.date, t.description, t.amount, t.category) for t in again]
    assert [t.description for t in generate(months=12, seed=4)] != [t.description for t in data]
    assert 400 < len(data) < 1500
    assert {t.category for t in data} == set(KEYS)
    assert any(t.amount > 0 and t.description.startswith(("REFUND", "RETURN")) for t in data)
    assert sum(t.date.month == 2 and t.date.day == 29 for t in data) >= 1


def test_training_is_deterministic(data, clf):
    other = Classifier(max_iter=120).fit(data, [t.category for t in data], seed=0)
    assert np.array_equal(clf.predict_proba(data[:50]), other.predict_proba(data[:50]))


def test_save_load_roundtrip(tmp_path, data, clf):
    clf.save(tmp_path / "m.npz")
    back = Classifier.load(tmp_path / "m.npz")
    assert np.allclose(back.predict_proba(data[:40]), clf.predict_proba(data[:40]))
    assert back.meta["n_holdout"] == clf.meta["n_holdout"]


def test_categorize_and_review_queue(data, clf):
    res = categorize(data, clf)
    assert len(res) == len(data)
    assert sum(r.category == r.label for r in res) / len(res) > 0.85
    q = review_queue(res, 10)
    assert [r.confidence for r in q] == sorted(r.confidence for r in q)
    assert all(r.source == "model" for r in q)
    assert any(r.recurring == "monthly" for r in res)


def test_metrics():
    y = np.array([0, 0, 1, 1])
    assert macro_f1(y, y, 3) == 1.0
    assert macro_f1(y, np.array([0, 1, 1, 1]), 3) == pytest.approx((2 / 3 + 0.8) / 2)
    p = np.array([[0.9, 0.1], [0.9, 0.1]])
    assert ece(p, np.array([0, 1])) == pytest.approx(0.4)


def test_learning_curve_runs(data):
    train, test = data[:300], data[300:450]
    curve = learning_curve(train, test, "uncertainty", seed=1, start=20, step=20, budget=60, max_iter=60)
    assert [n for n, _ in curve] == [20, 40, 60]
    assert all(0 <= a <= 1 for _, a in curve)


def test_report_renders_self_contained(data, clf):
    res = categorize(data, clf)
    rec = detect_recurring(data, {r.id: r.category for r in res})
    page = render_report(res, rec, review_queue(res, 10), np.array(clf.meta["holdout_confusion"]), list(KEYS),
                         "held-out", clf.meta, "statement.csv")
    assert page.startswith("<!doctype html>")
    assert page.count("<svg") >= 2
    for view in ("overview", "recurring", "review", "model", "about"):
        assert f'id="v-{view}"' in page
    assert "Not tax advice" in page
    assert not re.search(r"<script[^>]+src=|<link[^>]+href=|https?://", page)
    assert "\u2014" not in page


def test_cli_end_to_end(tmp_path, capsys):
    d = tmp_path / "data"
    assert main(["generate", "--out", str(d), "--months", "6", "--seed", "2"]) == 0
    model = tmp_path / "m.npz"
    assert main(["train", str(d / "transactions_labeled.csv"), "--model", str(model)]) == 0
    out = tmp_path / "out"
    assert main(["categorize", str(d / "bank_export.csv"), "--model", str(model), "--out", str(out),
                 "--report", str(out / "report.html")]) == 0
    assert main(["categorize", str(d / "statement.ofx"), "--model", str(model), "--out", str(tmp_path / "o2")]) == 0
    assert main(["review", str(out / "categorized.csv"), "--n", "5", "--out", str(tmp_path / "review.csv")]) == 0
    lines = (tmp_path / "review.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6
    labeled = [lines[0]] + [ln + "meals" for ln in lines[1:3]]  # label is the last, empty column
    (tmp_path / "review.csv").write_text("\n".join(labeled) + "\n", encoding="utf-8")
    assert main(["train", str(d / "transactions_labeled.csv"), "--labels", str(tmp_path / "review.csv"),
                 "--model", str(model)]) == 0
    assert "2 relabeled" in capsys.readouterr().out
    assert main(["recurring", str(d / "bank_export.csv")]) == 0
    report = tmp_path / "r.html"
    assert main(["report", str(out / "categorized.json"), "--model", str(model), "--out", str(report)]) == 0
    assert report.stat().st_size > 10_000
    assert main(["categorize", str(d / "bank_export.csv"), "--out", str(out)]) == 2
