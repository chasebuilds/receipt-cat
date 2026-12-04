"""The transaction record shared by every reader and stage."""

from __future__ import annotations

import datetime as dt
import hashlib
from dataclasses import dataclass


@dataclass
class Txn:
    date: dt.date
    description: str
    amount: float
    balance: float | None = None
    category: str | None = None  # a known label, when the input has one
    ref: str = ""  # bank reference (OFX FITID), if any
    id: str = ""


def assign_ids(txns: list[Txn]) -> list[Txn]:
    """Give each transaction a stable id from its content.

    Identical rows (same day, text and amount) get an occurrence counter so they stay distinct.
    """
    seen: dict[str, int] = {}
    for t in txns:
        if t.id:
            continue
        base = t.ref or f"{t.date.isoformat()}|{t.description}|{t.amount:.2f}"
        n = seen.get(base, 0)
        seen[base] = n + 1
        t.id = hashlib.sha1(f"{base}|{n}".encode()).hexdigest()[:12]
    return txns
