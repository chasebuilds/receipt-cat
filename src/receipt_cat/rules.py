"""User categorization rules in TOML.

    [aliases]
    "OFC SUPPLY DEPOT" = "Office Supply Depot"

    [[rule]]
    name = "office rent"
    category = "rent"
    priority = 100
    contains = ["OAKRIDGE PROPERTY"]   # any of these substrings
    amount_min = -5000                 # signed amount bounds, inclusive
    amount_max = -500
    day_min = 1                        # day-of-month window, inclusive
    day_max = 5

Conditions: `exact` (whole merchant or description equals one of the values), `contains`,
`regex`, `amount_min` / `amount_max` (signed; set `abs_amount = true` to compare magnitudes),
`day_min` / `day_max`. `field` picks what text conditions look at: "description" (raw,
default) or "merchant" (cleaned name). Every condition present must hold. The highest
priority match wins; ties go to the rule that appears first in the file.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .categories import KEYS
from .normalize import canonical_merchant
from .txn import Txn

_ALLOWED = {"name", "category", "priority", "exact", "contains", "regex", "amount_min", "amount_max", "abs_amount",
            "day_min", "day_max", "field"}


def _as_list(v) -> list[str]:
    if v is None:
        return []
    return [str(x) for x in (v if isinstance(v, list) else [v])]


@dataclass
class Rule:
    name: str
    category: str
    priority: int = 0
    exact: list[str] = field(default_factory=list)
    contains: list[str] = field(default_factory=list)
    regex: str | None = None
    amount_min: float | None = None
    amount_max: float | None = None
    abs_amount: bool = False
    day_min: int | None = None
    day_max: int | None = None
    field: str = "description"
    order: int = 0
    _rx: re.Pattern | None = None

    def __post_init__(self) -> None:
        if self.field not in ("description", "merchant"):
            raise ValueError(f"rule {self.name!r}: field must be 'description' or 'merchant'")
        self._rx = re.compile(self.regex, re.IGNORECASE) if self.regex else None
        if not (self.exact or self.contains or self._rx or self.amount_min is not None
                or self.amount_max is not None or self.day_min is not None or self.day_max is not None):
            raise ValueError(f"rule {self.name!r} has no conditions")

    def matches(self, txn: Txn, merchant: str) -> bool:
        text = (merchant if self.field == "merchant" else txn.description).upper()
        if self.exact and not any(" ".join(text.split()) == " ".join(e.upper().split()) for e in self.exact):
            return False
        if self.contains and not any(c.upper() in text for c in self.contains):
            return False
        if self._rx and not self._rx.search(text):
            return False
        amt = abs(txn.amount) if self.abs_amount else txn.amount
        if self.amount_min is not None and amt < self.amount_min:
            return False
        if self.amount_max is not None and amt > self.amount_max:
            return False
        if self.day_min is not None and txn.date.day < self.day_min:
            return False
        return not (self.day_max is not None and txn.date.day > self.day_max)


@dataclass
class RuleSet:
    rules: list[Rule] = field(default_factory=list)
    aliases: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rules.sort(key=lambda r: (-r.priority, r.order))

    def match(self, txn: Txn, merchant: str | None = None) -> Rule | None:
        m = merchant if merchant is not None else canonical_merchant(txn.description, self.aliases)
        return next((r for r in self.rules if r.matches(txn, m)), None)


def parse_rules(text: str, categories: tuple[str, ...] = KEYS) -> RuleSet:
    data = tomllib.loads(text)
    rules = []
    for i, raw in enumerate(data.get("rule", [])):
        unknown = set(raw) - _ALLOWED
        if unknown:
            raise ValueError(f"rule #{i + 1}: unknown keys {sorted(unknown)}")
        cat = raw.get("category")
        if cat not in categories:
            raise ValueError(f"rule #{i + 1}: category {cat!r} is not one of {', '.join(categories)}")
        rules.append(Rule(
            name=str(raw.get("name", f"rule {i + 1}")), category=cat, priority=int(raw.get("priority", 0)),
            exact=_as_list(raw.get("exact")), contains=_as_list(raw.get("contains")), regex=raw.get("regex"),
            amount_min=raw.get("amount_min"), amount_max=raw.get("amount_max"),
            abs_amount=bool(raw.get("abs_amount", False)), day_min=raw.get("day_min"), day_max=raw.get("day_max"),
            field=raw.get("field", "description"), order=i,
        ))
    aliases = {str(k): str(v) for k, v in data.get("aliases", {}).items()}
    return RuleSet(rules, aliases)


def load_rules(path: str | Path) -> RuleSet:
    return parse_rules(Path(path).read_text(encoding="utf-8"))
