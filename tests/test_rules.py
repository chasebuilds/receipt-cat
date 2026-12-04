import datetime as dt
from pathlib import Path

import pytest

from receipt_cat.rules import load_rules, parse_rules
from receipt_cat.txn import Txn


def t(desc, amount=-10.0, day=10):
    return Txn(dt.date(2024, 3, day), desc, amount)


RULES = """
[[rule]]
name = "low priority coffee"
category = "meals"
priority = 1
contains = "COFFEE"

[[rule]]
name = "big coffee order is supplies"
category = "supplies"
priority = 50
contains = ["COFFEE"]
amount_max = -100

[[rule]]
name = "first tie"
category = "advertising"
priority = 5
regex = "PROMO"

[[rule]]
name = "second tie"
category = "office_expense"
priority = 5
regex = "PROMO"

[[rule]]
name = "rent window"
category = "rent"
priority = 10
exact = ["Oakridge Realty Rent"]
field = "merchant"
day_min = 1
day_max = 5
"""


def test_priority_beats_order():
    rs = parse_rules(RULES)
    assert rs.match(t("BRIGHTLINE COFFEE", -8.0)).name == "low priority coffee"
    assert rs.match(t("BRIGHTLINE COFFEE BEANS WHOLESALE", -240.0)).name == "big coffee order is supplies"


def test_tie_goes_to_first_rule_in_file():
    assert parse_rules(RULES).match(t("BILLBOARD PROMO")).name == "first tie"


def test_exact_merchant_and_day_window():
    rs = parse_rules(RULES)
    assert rs.match(t("ACH DEBIT OAKRIDGE REALTY RENT WEB ID 000123", -1850, day=1)).category == "rent"
    assert rs.match(t("ACH DEBIT OAKRIDGE REALTY RENT", -1850, day=20)) is None
    assert rs.match(t("OAKRIDGE REALTY RENT DEPOSIT REFUND", -1850, day=2)) is None


def test_abs_amount_and_amount_bounds():
    rs = parse_rules('[[rule]]\ncategory = "bank_fees"\nregex = "FEE$"\nabs_amount = true\namount_max = 50\n')
    assert rs.match(t("WIRE TRANSFER FEE", -25.0)) is not None
    assert rs.match(t("WIRE TRANSFER FEE", -75.0)) is None


def test_validation_errors():
    with pytest.raises(ValueError, match="category"):
        parse_rules('[[rule]]\ncategory = "snacks"\ncontains = "X"\n')
    with pytest.raises(ValueError, match="no conditions"):
        parse_rules('[[rule]]\ncategory = "meals"\n')
    with pytest.raises(ValueError, match="unknown keys"):
        parse_rules('[[rule]]\ncategory = "meals"\ncontains = "X"\nlimit = 3\n')


def test_example_rules_file_loads():
    rs = load_rules(Path(__file__).parents[1] / "examples" / "rules.example.toml")
    assert rs.rules[0].priority >= rs.rules[-1].priority
    assert rs.match(t("ONLINE TRANSFER TO SAVINGS XXXXXX0002", -500)).category == "transfers"
    assert rs.match(t("MONTHLY SERVICE FEE", -15)).category == "bank_fees"
