"""Default small-business chart of accounts.

The expense categories are loosely inspired by the expense lines of IRS Schedule C
(Form 1040), "Profit or Loss From Business". The line references are a rough guide
for bookkeeping, not a mapping you should file from.

NOT TAX ADVICE. Ask a qualified tax professional how a transaction should be treated.
"""

from __future__ import annotations

from dataclasses import dataclass

NOT_TAX_ADVICE = (
    "Categories are a bookkeeping aid loosely inspired by IRS Schedule C. "
    "This is not tax advice; confirm treatment with a qualified tax professional."
)


@dataclass(frozen=True)
class Category:
    key: str
    label: str
    schedule_c: str
    kind: str  # expense | income | transfer | equity


CATEGORIES: tuple[Category, ...] = (
    Category("advertising", "Advertising", "Sch. C line 8", "expense"),
    Category("car_truck", "Car and truck", "Sch. C line 9", "expense"),
    Category("contract_labor", "Contract labor", "Sch. C line 11", "expense"),
    Category("insurance", "Insurance", "Sch. C line 15", "expense"),
    Category("legal_professional", "Legal and professional", "Sch. C line 17", "expense"),
    Category("office_expense", "Office expense", "Sch. C line 18", "expense"),
    Category("rent", "Rent or lease", "Sch. C line 20", "expense"),
    Category("repairs", "Repairs and maintenance", "Sch. C line 21", "expense"),
    Category("supplies", "Supplies", "Sch. C line 22", "expense"),
    Category("taxes_licenses", "Taxes and licenses", "Sch. C line 23", "expense"),
    Category("travel", "Travel", "Sch. C line 24a", "expense"),
    Category("meals", "Meals", "Sch. C line 24b", "expense"),
    Category("utilities", "Utilities", "Sch. C line 25", "expense"),
    Category("software", "Software subscriptions", "Sch. C line 27a (other)", "expense"),
    Category("bank_fees", "Bank fees", "Sch. C line 27a (other)", "expense"),
    Category("owner_draw", "Owner draw", "equity, not an expense", "equity"),
    Category("income", "Income", "Sch. C line 1", "income"),
    Category("transfers", "Transfers", "between own accounts", "transfer"),
)

KEYS: tuple[str, ...] = tuple(c.key for c in CATEGORIES)
BY_KEY: dict[str, Category] = {c.key: c for c in CATEGORIES}


def label(key: str) -> str:
    cat = BY_KEY.get(key)
    return cat.label if cat else key


def is_expense(key: str) -> bool:
    cat = BY_KEY.get(key)
    return bool(cat and cat.kind == "expense")
