"""Reading inputs, categorizing (rules first, then the model) and writing results."""

from __future__ import annotations

import csv
import datetime as dt
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .classifier import Classifier
from .io_csv import read_csv
from .normalize import canonical_merchant
from .ofx import read_ofx
from .recurring import Recurring, detect_recurring
from .rules import RuleSet
from .txn import Txn

LOW_CONFIDENCE = 0.6


@dataclass
class Result:
    id: str
    date: str
    description: str
    merchant: str
    amount: float
    category: str
    confidence: float
    source: str  # rule | model | none
    rule: str
    alt_category: str
    alt_confidence: float
    recurring: str
    label: str  # the input's own label, if it had one

    @property
    def low_confidence(self) -> bool:
        return self.source == "model" and self.confidence < LOW_CONFIDENCE


RESULT_FIELDS = list(Result.__dataclass_fields__)


def read_transactions(path: str | Path, mapping: dict | None = None, date_format: str | None = None) -> list[Txn]:
    p = Path(path)
    if p.suffix.lower() in (".ofx", ".qfx"):
        return read_ofx(p)
    head = p.read_bytes()[:2048].decode("latin-1", errors="replace").upper()
    if "<OFX>" in head or "OFXHEADER" in head:
        return read_ofx(p)
    return read_csv(p, mapping, date_format)[0]


def categorize(txns: list[Txn], classifier: Classifier | None = None, rules: RuleSet | None = None) -> list[Result]:
    aliases = rules.aliases if rules else None
    merchants = [canonical_merchant(t.description, aliases) for t in txns]
    rule_hits = [rules.match(t, m) if rules else None for t, m in zip(txns, merchants, strict=True)]
    need = [i for i, r in enumerate(rule_hits) if r is None]
    probs = classifier.predict_proba([txns[i] for i in need]) if classifier and need else None
    model_out: dict[int, tuple[str, float, str, float]] = {}
    if probs is not None:
        top2 = np.argsort(-probs, axis=1)[:, :2]
        for row, i in enumerate(need):
            a, b = top2[row]
            model_out[i] = (classifier.classes[a], float(probs[row, a]), classifier.classes[b], float(probs[row, b]))
    cats: dict[str, str] = {}
    results = []
    for i, t in enumerate(txns):
        r = rule_hits[i]
        if r is not None:
            cat, conf, src, alt, altc = r.category, 1.0, "rule", "", 0.0
        elif i in model_out:
            cat, conf, alt, altc = model_out[i]
            src = "model"
        else:
            cat, conf, src, alt, altc = "uncategorized", 0.0, "none", "", 0.0
        cats[t.id] = cat
        results.append(Result(t.id, t.date.isoformat(), t.description, merchants[i], t.amount, cat, round(conf, 4), src,
                              r.name if r else "", alt, round(altc, 4), "", t.category or ""))
    rec = detect_recurring(txns, cats, aliases)
    cadence = {r.merchant: r.cadence for r in rec}
    for res, t in zip(results, txns, strict=True):
        res.recurring = cadence.get(res.merchant, "") if t.amount != 0 else ""
    return results


def review_queue(results: list[Result], n: int = 25) -> list[Result]:
    """Lowest-confidence model decisions first (uncertainty sampling)."""
    pool = [r for r in results if r.source == "model"]
    return sorted(pool, key=lambda r: (r.confidence, r.confidence - r.alt_confidence, r.id))[:n]


def write_results(results: list[Result], out_dir: str | Path, recurring: list[Recurring] | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = out / "categorized.csv", out / "categorized.json"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))
    payload = {"generated": dt.date.today().isoformat(), "transactions": [asdict(r) for r in results],
               "recurring": [r.to_dict() for r in (recurring or [])]}
    json_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return {"csv": csv_path, "json": json_path}


def read_results(path: str | Path) -> list[Result]:
    p = Path(path)
    if p.suffix.lower() == ".json":
        rows = json.loads(p.read_text(encoding="utf-8"))["transactions"]
    else:
        with open(p, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    out = []
    for row in rows:
        vals = {k: row.get(k, "") for k in RESULT_FIELDS}
        for k in ("amount", "confidence", "alt_confidence"):
            vals[k] = float(vals[k] or 0)
        out.append(Result(**vals))
    return out


def results_to_txns(results: list[Result]) -> list[Txn]:
    return [Txn(date=dt.date.fromisoformat(r.date), description=r.description, amount=r.amount,
                category=r.label or None, id=r.id) for r in results]


def write_review(results: list[Result], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "date", "description", "amount", "predicted", "confidence", "alternative", "label"])
        for r in results:
            w.writerow([r.id, r.date, r.description, f"{r.amount:.2f}", r.category, f"{r.confidence:.3f}",
                        r.alt_category, ""])


def read_labels(path: str | Path) -> list[Txn]:
    """Rows from a review CSV (or any labeled CSV) whose `label` or `category` column is filled in."""
    out = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            lab = (row.get("label") or row.get("category") or "").strip()
            if not lab:
                continue
            out.append(Txn(date=dt.date.fromisoformat(row["date"].strip()), description=row["description"],
                           amount=float(row["amount"]), category=lab, id=row.get("id", "") or ""))
    return out
