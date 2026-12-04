"""Command line: generate, train, categorize, review, recurring, report, eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .categories import KEYS, NOT_TAX_ADVICE, label
from .classifier import Classifier
from .io_csv import parse_mapping
from .pipeline import (
    categorize,
    read_labels,
    read_results,
    read_transactions,
    results_to_txns,
    review_queue,
    write_results,
    write_review,
)
from .recurring import detect_recurring
from .report import render_report
from .rules import load_rules


def _read(args, path: str):
    return read_transactions(path, parse_mapping(getattr(args, "map", None)), getattr(args, "date_format", None))


def cmd_generate(args) -> int:
    from .generate import write_all

    paths = write_all(args.out, months=args.months, seed=args.seed)
    for k, p in paths.items():
        print(f"{k:8s} {p}")
    return 0


def cmd_train(args) -> int:
    txns = []
    for path in args.inputs:
        txns += _read(args, path)
    by_id = {t.id: t for t in txns}
    added = updated = 0
    for path in args.labels or []:
        for lt in read_labels(path):
            if lt.id and lt.id in by_id:
                by_id[lt.id].category = lt.category
                updated += 1
            else:
                txns.append(lt)
                added += 1
    labeled = [t for t in txns if t.category in KEYS]
    unlabeled = [t for t in txns if t.category not in KEYS]
    if len(labeled) < 10:
        print(f"need at least 10 labeled rows with a category in {', '.join(KEYS)}; found {len(labeled)}",
              file=sys.stderr)
        return 2
    clf = Classifier(l2=args.l2).fit(labeled, [t.category for t in labeled], seed=args.seed, unlabeled=unlabeled)
    clf.save(args.model)
    m = clf.meta
    print(f"trained on {m['n_train']} rows ({updated} relabeled, {added} added from review files), "
          f"{m['n_features']} features, {m['optimizer']['iterations']} L-BFGS iterations")
    if m.get("n_holdout"):
        print(f"held-out accuracy {m['holdout_accuracy']:.1%} on {m['n_holdout']} rows, "
              f"temperature {m['temperature']:.2f}")
    print(f"saved {args.model}")
    return 0


def cmd_categorize(args) -> int:
    txns = _read(args, args.input)
    clf = Classifier.load(args.model) if args.model else None
    rules = load_rules(args.rules) if args.rules else None
    if clf is None and rules is None:
        print("pass --model and/or --rules", file=sys.stderr)
        return 2
    results = categorize(txns, clf, rules)
    rec = detect_recurring(txns, {r.id: r.category for r in results}, rules.aliases if rules else None)
    paths = write_results(results, args.out, rec)
    low = sum(r.low_confidence for r in results)
    print(f"{len(results)} transactions: {sum(r.source == 'rule' for r in results)} by rule, "
          f"{sum(r.source == 'model' for r in results)} by model, {low} low-confidence, {len(rec)} recurring series")
    print(f"wrote {paths['csv']} and {paths['json']}")
    if args.report:
        _write_report(results, rec, clf, Path(args.report), Path(args.input).name)
    print(NOT_TAX_ADVICE)
    return 0


def cmd_review(args) -> int:
    results = read_results(args.categorized)
    queue = review_queue(results, args.n)
    write_review(queue, args.out)
    for r in queue:
        print(f"{r.confidence:5.0%}  {r.date}  {r.amount:>10.2f}  {label(r.category):24s} {r.description[:60]}")
    print(f"\nwrote {len(queue)} rows to {args.out}; fill in the 'label' column with one of:\n  {', '.join(KEYS)}")
    print(f"then: receipt-cat train <labeled data> --labels {args.out} --model <model.npz>")
    return 0


def cmd_recurring(args) -> int:
    txns = _read(args, args.input)
    rules = load_rules(args.rules) if args.rules else None
    rec = detect_recurring(txns, aliases=rules.aliases if rules else None)
    for r in rec:
        print(f"{r.cadence:9s} {r.merchant[:34]:34s} x{r.count:<3d} {r.typical_amount:>10.2f}  "
              f"band {r.band_low:.2f}-{r.band_high:.2f}  next {r.next_expected}")
    print(f"{len(rec)} recurring series")
    if args.json:
        Path(args.json).write_text(json.dumps([r.to_dict() for r in rec], indent=1), encoding="utf-8")
    return 0


def _write_report(results, rec, clf: Classifier | None, out: Path, source: str) -> None:
    confusion, note, classes = None, "", list(KEYS)
    labeled = [r for r in results if r.label in KEYS and r.category in KEYS]
    if labeled:
        idx = {c: i for i, c in enumerate(KEYS)}
        confusion = np.zeros((len(KEYS), len(KEYS)), dtype=np.int64)
        for r in labeled:
            confusion[idx[r.label], idx[r.category]] += 1
        note = "Input labels vs final categories (rules and model) on every labeled row of this file."
    elif clf and clf.meta.get("holdout_confusion"):
        confusion = np.array(clf.meta["holdout_confusion"])
        classes = list(clf.classes)
        note = "From the model's held-out calibration split at training time."
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(results, rec, review_queue(results, 25), confusion, classes, note,
                                 clf.meta if clf else None, source), encoding="utf-8")
    print(f"wrote {out}")


def cmd_report(args) -> int:
    results = read_results(args.categorized)
    clf = Classifier.load(args.model) if args.model else None
    rec = detect_recurring(results_to_txns(results), {r.id: r.category for r in results})
    _write_report(results, rec, clf, Path(args.out), Path(args.categorized).name)
    return 0


def cmd_eval(args) -> int:
    from .evaluate import run_eval, to_markdown

    res = run_eval(seed=args.seed, months=args.months, repeats=args.repeats, budget=args.budget)
    md = to_markdown(res)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(md, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="receipt-cat", description="Categorize bank transactions for small-business "
                                "bookkeeping: rules, a from-scratch classifier and recurring-charge detection.",
                                epilog=NOT_TAX_ADVICE)
    p.add_argument("--version", action="version", version=f"receipt-cat {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def input_opts(sp):
        sp.add_argument("--map", help="column override, e.g. date=Posted,description=Payee,amount=Amt (or indexes)")
        sp.add_argument("--date-format", help="strptime format, e.g. %%d/%%m/%%Y, when detection guesses wrong")

    g = sub.add_parser("generate", help="write a synthetic labeled statement, a bank-style CSV and an OFX file")
    g.add_argument("--out", default="data")
    g.add_argument("--months", type=int, default=24)
    g.add_argument("--seed", type=int, default=7)
    g.set_defaults(func=cmd_generate)

    t = sub.add_parser("train", help="train the classifier on labeled CSV/OFX rows plus any review labels")
    t.add_argument("inputs", nargs="+")
    t.add_argument("--labels", action="append", help="review CSV with a filled 'label' column (repeatable)")
    t.add_argument("--model", default="model.npz")
    t.add_argument("--l2", type=float, default=1e-4)
    t.add_argument("--seed", type=int, default=0)
    input_opts(t)
    t.set_defaults(func=cmd_train)

    c = sub.add_parser("categorize", help="categorize a CSV/OFX/QFX file")
    c.add_argument("input")
    c.add_argument("--model")
    c.add_argument("--rules")
    c.add_argument("--out", default="out")
    c.add_argument("--report", help="also write the HTML report here")
    input_opts(c)
    c.set_defaults(func=cmd_categorize)

    r = sub.add_parser("review", help="list the lowest-confidence rows and write a CSV to label")
    r.add_argument("categorized")
    r.add_argument("--n", type=int, default=25)
    r.add_argument("--out", default="review.csv")
    r.set_defaults(func=cmd_review)

    rc = sub.add_parser("recurring", help="detect recurring charges")
    rc.add_argument("input")
    rc.add_argument("--rules")
    rc.add_argument("--json")
    input_opts(rc)
    rc.set_defaults(func=cmd_recurring)

    rp = sub.add_parser("report", help="render the HTML report from categorized output")
    rp.add_argument("categorized")
    rp.add_argument("--model")
    rp.add_argument("--out", default="out/report.html")
    rp.set_defaults(func=cmd_report)

    e = sub.add_parser("eval", help="held-out accuracy, macro-F1, calibration and the active-learning curve")
    e.add_argument("--out", default="eval/results.md")
    e.add_argument("--seed", type=int, default=7)
    e.add_argument("--months", type=int, default=36)
    e.add_argument("--repeats", type=int, default=3)
    e.add_argument("--budget", type=int, default=400)
    e.set_defaults(func=cmd_eval)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
