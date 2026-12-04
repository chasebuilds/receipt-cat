"""Recurring-charge detection: same merchant, regular cadence, stable amount band.

Cadences are matched on the calendar, not on a fixed day count:

* weekly / biweekly: gaps of 7 (+-1) or 14 (+-2) days;
* monthly: each charge lands near the anchor day of a consecutive month, with the anchor
  clamped to the month's length, so a charge on the 31st is expected on Feb 28 (or 29),
  Apr 30 and so on. A charge can drift a few days (weekends, holidays) and still count;
* annual: the same month and day a year later, with Feb 29 clamped to Feb 28.

A series is recurring when at least 75% of its steps fit one cadence and at least 80% of its
amounts sit within 25% (or $2) of the median amount.
"""

from __future__ import annotations

import calendar
import datetime as dt
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from .normalize import canonical_merchant
from .txn import Txn

MIN_COUNT = {"weekly": 4, "biweekly": 3, "monthly": 3, "annual": 2}


@dataclass
class Recurring:
    merchant: str
    cadence: str
    count: int
    typical_amount: float
    band_low: float
    band_high: float
    first_date: str
    last_date: str
    next_expected: str
    category: str | None
    fit: float  # share of steps that match the cadence

    def to_dict(self) -> dict:
        return asdict(self)


def clamp_date(year: int, month: int, day: int) -> dt.date:
    while month > 12:
        year, month = year + 1, month - 12
    while month < 1:
        year, month = year - 1, month + 12
    return dt.date(year, month, min(day, calendar.monthrange(year, month)[1]))


def _monthly_fit(dates: list[dt.date], anchor_day: int, tol: int = 3) -> tuple[float, int]:
    """Share of consecutive charges one month apart, each within tol days of the clamped anchor."""
    idx = []
    for d in dates:
        best = None
        for off in (-1, 0, 1):
            exp = clamp_date(d.year, d.month + off, anchor_day)
            dist = abs((d - exp).days)
            if dist <= tol and (best is None or dist < best[0]):
                best = (dist, exp.year * 12 + exp.month)
        idx.append(best[1] if best else None)
    steps = [(a, b) for a, b in zip(idx, idx[1:], strict=False)]
    good = sum(1 for a, b in steps if a is not None and b is not None and b - a == 1)
    skips = sum(1 for a, b in steps if a is not None and b is not None and b - a == 2)
    return (good + 0.5 * skips) / max(len(steps), 1), good


def _annual_fit(dates: list[dt.date], tol: int = 7) -> float:
    steps = list(zip(dates, dates[1:], strict=False))
    good = sum(1 for a, b in steps if abs((b - clamp_date(a.year + 1, a.month, a.day)).days) <= tol)
    return good / max(len(steps), 1)


def _interval_fit(dates: list[dt.date], days: int, tol: int) -> float:
    gaps = [(b - a).days for a, b in zip(dates, dates[1:], strict=False)]
    return sum(1 for g in gaps if abs(g - days) <= tol) / max(len(gaps), 1)


def classify_cadence(dates: list[dt.date]) -> tuple[str | None, float, int]:
    """Return (cadence, fit, anchor_day) for sorted dates, or (None, best_fit, 0)."""
    dates = sorted(dates)
    if len(dates) < 2:
        return None, 0.0, 0
    anchor = Counter(d.day for d in dates).most_common()
    # Prefer the largest frequent day so month-end series (31, 28, 31, 30) anchor on 31.
    top = anchor[0][1]
    anchor_day = max(d for d, c in anchor if c == top)
    cands = []
    if len(dates) >= MIN_COUNT["weekly"]:
        cands.append(("weekly", _interval_fit(dates, 7, 1)))
    if len(dates) >= MIN_COUNT["biweekly"]:
        cands.append(("biweekly", _interval_fit(dates, 14, 2)))
    if len(dates) >= MIN_COUNT["monthly"]:
        cands.append(("monthly", _monthly_fit(dates, anchor_day)[0]))
    if len(dates) >= MIN_COUNT["annual"]:
        cands.append(("annual", _annual_fit(dates)))
    if not cands:
        return None, 0.0, 0
    name, fit = max(cands, key=lambda c: c[1])
    return (name if fit >= 0.75 else None), fit, anchor_day


def next_date(last: dt.date, cadence: str, anchor_day: int) -> dt.date:
    if cadence == "weekly":
        return last + dt.timedelta(days=7)
    if cadence == "biweekly":
        return last + dt.timedelta(days=14)
    if cadence == "monthly":
        return clamp_date(last.year, last.month + 1, anchor_day)
    return clamp_date(last.year + 1, last.month, anchor_day)


def stable_band(amounts: list[float]) -> tuple[bool, float, float, float]:
    a = np.abs(np.asarray(amounts, dtype=float))
    med = float(np.median(a))
    tol = max(0.25 * med, 2.0)
    inside = a[np.abs(a - med) <= tol]
    ok = len(inside) >= 0.8 * len(a)
    return ok, med, float(inside.min() if len(inside) else a.min()), float(inside.max() if len(inside) else a.max())


def detect_recurring(txns: list[Txn], categories: dict[str, str] | None = None,
                     aliases: dict[str, str] | None = None) -> list[Recurring]:
    """Find recurring series among outflows and inflows separately. `categories` maps txn id -> category."""
    groups: dict[tuple[str, bool], list[Txn]] = defaultdict(list)
    for t in txns:
        if t.amount == 0:
            continue
        groups[(canonical_merchant(t.description, aliases), t.amount > 0)].append(t)
    out = []
    for (merchant, _inflow), items in groups.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda t: t.date)
        # Collapse same-day duplicates (split tenders, pre-auth plus final) into one charge.
        by_day: dict[dt.date, list[Txn]] = defaultdict(list)
        for t in items:
            by_day[t.date].append(t)
        dates = sorted(by_day)
        amounts = [sum(t.amount for t in by_day[d]) for d in dates]
        cadence, fit, anchor = classify_cadence(dates)
        if cadence is None:
            continue
        if cadence == "annual":  # anchor on the largest day seen in that month, so Feb 29 survives Feb 28 years
            anchor = max(d.day for d in dates if d.month == dates[-1].month)
        ok, med, lo, hi = stable_band(amounts)
        if not ok:
            continue
        cats = Counter((categories or {}).get(t.id) or t.category for t in items)
        cats.pop(None, None)
        sign = 1 if amounts[0] > 0 else -1
        out.append(Recurring(
            merchant=merchant, cadence=cadence, count=len(dates), typical_amount=round(sign * med, 2),
            band_low=round(lo, 2), band_high=round(hi, 2), first_date=dates[0].isoformat(),
            last_date=dates[-1].isoformat(), next_expected=next_date(dates[-1], cadence, anchor).isoformat(),
            category=cats.most_common(1)[0][0] if cats else None, fit=round(fit, 3)))
    order = {"weekly": 0, "biweekly": 1, "monthly": 2, "annual": 3}
    out.sort(key=lambda r: (order[r.cadence], -abs(r.typical_amount), r.merchant))
    return out
