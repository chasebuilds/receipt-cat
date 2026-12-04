"""Synthetic small-business bank statements with ground-truth categories.

Every merchant, client and city here is invented. Names are built from generic words
("Brightline Coffee", "Office Supply Depot") so that no real company or trademark appears.
Descriptors are rendered with the messy conventions real exports use: point-of-sale prefixes,
processor prefixes, store numbers, city and state tails, masked card suffixes and reference ids.

The statement includes fixed-amount subscriptions, month-end and weekly charges, variable
utilities, transfers, owner draws, refunds, some ambiguous merchants whose category depends on
the purchase, and a small rate of label noise.
"""

from __future__ import annotations

import csv
import datetime as dt
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

from .ofx import write_ofx
from .recurring import clamp_date
from .txn import Txn, assign_ids

CITIES = [("LAKEVIEW", "OH"), ("OAKDALE", "TX"), ("FAIRHAVEN", "WA"), ("MILLBROOK", "NY"), ("RIVERTON", "WA"),
          ("CEDAR GROVE", "NJ"), ("PINE BLUFFS", "WY"), ("SILVERTON", "OR"), ("MAPLE FALLS", "MN"),
          ("WESTFORD", "MA"), ("BAYSIDE", "CA"), ("HOLLIS", "NH"), ("GLENWOOD", "IA"), ("ASHFORD", "CT")]

# category -> (first words, second words, amount range, expected count per month)
POOLS: dict[str, tuple[list[str], list[str], tuple[float, float], float]] = {
    "meals": (["Brightline", "Copper Kettle", "Juniper", "Red Fern", "Little Harbor", "Blue Heron", "Maple Street",
               "Golden Spoon", "Sunny Side", "Two Rivers", "Lantern", "Wildflower", "Corner", "Hearth"],
              ["Coffee", "Cafe", "Diner", "Grill", "Bakery", "Taqueria", "Pizza", "Noodle House", "Bistro", "Deli",
               "Espresso", "Kitchen"], (6, 95), 11),
    "car_truck": (["Quick", "Roadway", "Speedy", "Highway", "Crossroads", "Northstar", "Sunrise", "Mile Marker"],
                  ["Fuel", "Gas", "Auto Parts", "Car Wash", "Oil Change", "Tire Center", "Fuel Stop", "Parking"],
                  (12, 140), 6),
    "advertising": (["Pixel", "Bright Sign", "Local Reach", "Signal", "Megaphone", "Billboard", "Clickpath"],
                    ["Ads", "Media", "Marketing", "Print Shop", "Signs", "Promo", "Mailers"], (25, 700), 1.6),
    "contract_labor": (["Tidy Crew", "Ace", "Northwind", "Swift", "Keen", "Steady Hands"],
                       ["Freelance", "Web Design", "Handyman Svc", "Labor Co", "Contractors", "Staffing"],
                       (90, 1400), 1.2),
    "insurance": (["Shield", "Harbor", "Evergreen", "Keystone", "Summit"],
                  ["Insurance", "Mutual Ins", "Assurance", "Ins Premium"], (80, 420), 0.15),
    "legal_professional": (["Ledgerwise", "Clearpath", "Brightbook", "Counsel Point", "Northgate", "Fairway"],
                           ["CPA", "Law Group", "Legal", "Accounting", "Tax Prep", "Advisors"], (120, 2400), 0.5),
    "office_expense": (["Office Supply", "Paper Trail", "Desk", "Inkwell", "Postal", "Copy Corner"],
                       ["Depot", "Outlet", "Print Center", "Postage", "Stationers", "Mail Center"], (6, 260), 2.8),
    "rent": (["Oakridge", "Riverbend", "Main Street", "Parkview"], ["Property Mgmt", "Properties", "Realty"],
             (1400, 1400), 0.0),
    "repairs": (["Fix-It", "Allied", "Precision", "Handy", "Reliable", "Bolt"],
                ["Repair", "Plumbing", "Electric", "HVAC Service", "Appliance Repair", "Computer Repair"],
                (60, 900), 0.8),
    "supplies": (["Hardware", "Bulk", "Packing", "Craft", "Builders", "Tool Shed"],
                 ["Barn", "Supply Co", "Warehouse", "Packaging", "Lumber", "Supply"], (10, 420), 4.5),
    "travel": (["Skyway", "Coastal", "Bluebird", "Starlight", "Northern", "Harborview"],
               ["Airlines", "Air", "Inn", "Hotel", "Suites", "Rail", "Car Rental"], (60, 850), 1.4),
    "utilities": (["Metro", "Valley", "Tri-County", "City", "Summit"],
                  ["Electric", "Power & Light", "Water Dept", "Gas Co", "Fiber Internet", "Wireless"], (40, 280), 0.0),
    "software": (["Cloudnest", "Taskwell", "Inboxly", "Pagecraft", "Sheetwise", "Vaultbin", "Meetloop", "Codeharbor",
                  "Snapforms", "Docuwell", "Pixelpost", "Planlane"],
                 ["Subscription", "Pro Plan", "App", "Monthly", "Cloud", "Software"], (5, 99), 0.4),
}

FEE_TEXT = ["MONTHLY SERVICE FEE", "OVERDRAFT FEE", "WIRE TRANSFER FEE", "FOREIGN TRANSACTION FEE", "ATM FEE",
            "STOP PAYMENT FEE", "RETURNED ITEM FEE", "PAPER STATEMENT FEE"]
TAX_TEXT = ["STATE DEPT OF REVENUE TAX PMT", "HEALTH DEPT PERMIT", "COUNTY CLERK PERMIT FEE",
            "STATE SALES TAX PAYMENT", "SECRETARY OF STATE ANNUAL REPORT", "COUNTY PROPERTY TAX"]
CLIENTS = ["Hollow Pine Studio", "Northside Dental", "Riverbend Yoga", "Cobalt Fitness", "Willow Lane Bakery",
           "Ironleaf Builders", "Sparrow Pediatrics", "Granite Peak Realty", "Meadowlark Farms"]
INCOME_TEXT = ["MOBILE DEPOSIT", "DEPOSIT", "CARD SETTLEMENT DEPOSIT", "MERCHANT SVCS SETTLEMENT", "REMOTE DEPOSIT"]
TRANSFER_TEXT = [("ONLINE TRANSFER TO SAVINGS XXXXXX0002", -1), ("ONLINE TRANSFER FROM SAVINGS XXXXXX0002", 1),
                 ("TRANSFER TO CREDIT CARD XXXX0003", -1), ("CREDIT CARD AUTOPAY PAYMENT", -1),
                 ("INTERNAL TRANSFER FROM MONEY MARKET", 1), ("TRANSFER TO RESERVE ACCT 000123", -1)]
DRAW_TEXT = ["ONLINE TRANSFER TO OWNER CHK XXXXXX0001", "OWNER DRAW", "ATM WITHDRAWAL", "TRANSFER TO PERSONAL CHK",
             "ATM CASH WITHDRAWAL"]

POS_PREFIXES = ["POS DEBIT", "POS PURCHASE", "DEBIT CARD PURCHASE", "CHECKCARD {mmdd}", "PURCHASE AUTHORIZED ON {md}",
                "DBT CRD {mmdd}", "VISA DEBIT", "CARD PURCHASE", ""]
PROC_PREFIXES = ["SQ *", "TST* ", "SP * ", "PY *"]

# Merchants whose category depends on what was bought: (name, [(category, weight), ...])
AMBIGUOUS = [
    ("Value Warehouse Club", [("supplies", 0.55), ("office_expense", 0.3), ("meals", 0.15)]),
    ("Main Street Market", [("meals", 0.6), ("supplies", 0.4)]),
    ("Everything Store Online", [("office_expense", 0.45), ("supplies", 0.45), ("software", 0.1)]),
    ("Corner Pharmacy & Gifts", [("office_expense", 0.5), ("supplies", 0.5)]),
]


@dataclass
class Merchant:
    name: str
    category: str
    style: dict = field(default_factory=dict)
    weight: float = 1.0
    mix: list[tuple[str, float]] | None = None


def _style(rng: random.Random) -> dict:
    city, st = rng.choice(CITIES)
    return {
        "prefix": rng.choice(POS_PREFIXES),
        "proc": rng.choice(PROC_PREFIXES) if rng.random() < 0.2 else "",
        "store": f"#{rng.randint(100, 9999)}" if rng.random() < 0.45 else (f"{rng.randint(1, 999):04d}"
                                                                          if rng.random() < 0.3 else ""),
        "city": city, "state": st,
        "loc": rng.random() < 0.7, "gap": rng.random() < 0.5, "card": rng.random() < 0.35,
        "ref": rng.random() < 0.25, "trunc": rng.random() < 0.15, "upper": True,
    }


def render(m: Merchant, date: dt.date, rng: random.Random) -> str:
    s = m.style
    name = m.name.upper()
    prefix = s["prefix"].format(mmdd=date.strftime("%m%d"), md=date.strftime("%m/%d"))
    body = f"{s['proc']}{name}".strip()
    if s["trunc"]:  # fixed-width merchant fields cut long names
        body = body[:16].rstrip()
    head = " ".join(x for x in [prefix, body, s["store"]] if x)
    tail = []
    if s["loc"]:
        head += "  " if s["gap"] else " "
        tail.append(f"{s['city']} {s['state']}")
    if s["card"]:
        tail.append("XXXX0001")
    if s["ref"]:
        tail.append(f"REF#{rng.randint(10_000_000, 99_999_999)}")
    return (head + " ".join(tail)).strip() if s["loc"] else " ".join([head, *tail]).strip()


def _amount(rng: random.Random, lo: float, hi: float) -> float:
    return round(math.exp(rng.uniform(math.log(lo), math.log(hi))), 2) if hi > lo else lo


def _months(start: dt.date, months: int) -> list[tuple[int, int]]:
    return [((start.month - 1 + k) // 12 + start.year, (start.month - 1 + k) % 12 + 1) for k in range(months)]


def generate(months: int = 24, seed: int = 7, start: dt.date = dt.date(2024, 1, 1), label_noise: float = 0.02,
             volume: float = 1.0) -> list[Txn]:
    """Return labeled transactions sorted by date. Deterministic for a given seed."""
    rng = random.Random(seed)
    end = clamp_date(start.year, start.month + months, 1) - dt.timedelta(days=1)
    merchants: dict[str, list[Merchant]] = {}
    for cat, (firsts, seconds, _, _) in POOLS.items():
        names = sorted({f"{a} {b}" for a in firsts for b in seconds})
        rng.shuffle(names)
        k = {"meals": 22, "supplies": 12, "car_truck": 12, "office_expense": 9, "software": 10}.get(cat, 7)
        merchants[cat] = [Merchant(n, cat, _style(rng), weight=1.0 / (i + 1) ** 0.8) for i, n in enumerate(names[:k])]
    ambiguous = [Merchant(n, mix[0][0], _style(rng), weight=1.0, mix=mix) for n, mix in AMBIGUOUS]
    out: list[Txn] = []

    def add(date: dt.date, desc: str, amount: float, cat: str) -> None:
        if start <= date <= end:
            out.append(Txn(date=date, description=desc, amount=round(amount, 2), category=cat))

    def rand_day(y: int, mo: int) -> dt.date:
        return dt.date(y, mo, rng.randint(1, clamp_date(y, mo, 31).day))

    # Fixed recurring charges.
    rent = merchants["rent"][0]
    subs = merchants["software"][:6]
    sub_price = {m.name: rng.choice([9.0, 12.0, 15.0, 19.99, 29.0, 49.0, 79.0]) for m in subs}
    sub_day = {m.name: rng.choice([1, 3, 8, 14, 21, 28, 30, 31]) for m in subs}
    util = merchants["utilities"][:4]
    util_base = {m.name: _amount(rng, 45, 260) for m in util}
    ins = merchants["insurance"][0]
    ins_amt = _amount(rng, 110, 380)
    cleaner = merchants["contract_labor"][0]
    domain = Merchant("Nameharbor Domains", "software", _style(rng))
    for y, mo in _months(start, months):
        add(dt.date(y, mo, 1), f"ACH DEBIT {rent.name.upper()} RENT {rng.choice(['', 'WEB ID 000123'])}".strip(),
            -1850.0, "rent")
        for m in subs:
            price = sub_price[m.name] * (1.2 if (y, mo) >= (start.year + 1, 7) and m is subs[0] else 1.0)
            d = clamp_date(y, mo, sub_day[m.name])
            add(d, f"RECURRING PAYMENT {m.name.upper()} {rng.choice(['', 'XXXX0001'])}".strip(), -round(price, 2),
                "software")
        for m in util:
            seasonal = 1 + 0.12 * math.cos(2 * math.pi * (mo - 1) / 12)
            d = clamp_date(y, mo, 12 + util.index(m) * 3) + dt.timedelta(days=rng.randint(-2, 2))
            amt = util_base[m.name] * seasonal * rng.uniform(.93, 1.07)
            add(d, f"ACH DEBIT {m.name.upper()} BILL PMT", -round(amt, 2),
                "utilities")
        add(clamp_date(y, mo, 15), f"ACH DEBIT {ins.name.upper()} PREMIUM", -ins_amt, "insurance")
        last = clamp_date(y, mo, 31)
        add(last, "MONTHLY SERVICE FEE", -15.0, "bank_fees")
        if mo in (1, 4, 6, 9):
            add(dt.date(y, mo, 15), "US TREASURY EST TAX PYMT", -round(_amount(rng, 800, 2600), -1), "taxes_licenses")
    # Weekly cleaner, annual domain and annual license on Feb 29 / Feb 28.
    d = start + dt.timedelta(days=(4 - start.weekday()) % 7)
    while d <= end:
        add(d, f"PAYMENT TO {cleaner.name.upper()}", -120.0, "contract_labor")
        d += dt.timedelta(days=7)
    for y in range(start.year, end.year + 1):
        add(dt.date(y, 3, 17), f"RECURRING PAYMENT {domain.name.upper()} ANNUAL", -36.0, "software")
        add(clamp_date(y, 2, 29), "CITY BUSINESS LICENSE RENEWAL", -150.0, "taxes_licenses")

    # Variable spending, income, transfers, draws, fees.
    for y, mo in _months(start, months):
        for cat, (_, _, (lo, hi), per_month) in POOLS.items():
            for _ in range(_poisson(rng, per_month * volume)):
                pool = merchants[cat]
                m = rng.choices(pool, weights=[x.weight for x in pool])[0]
                dd = rand_day(y, mo)
                add(dd, render(m, dd, rng), -_amount(rng, lo, hi), cat)
        for _ in range(_poisson(rng, 2.5 * volume)):
            m = rng.choice(ambiguous)
            cat = rng.choices([c for c, _ in m.mix], weights=[w for _, w in m.mix])[0]
            lo, hi = POOLS[cat][2]
            dd = rand_day(y, mo)
            add(dd, render(m, dd, rng), -_amount(rng, lo, min(hi, 300)), cat)
        for _ in range(_poisson(rng, 7 * volume)):
            dd = rand_day(y, mo)
            if rng.random() < 0.55:
                client = rng.choice(CLIENTS).upper()
                desc = rng.choice([f"ACH CREDIT {client} PAYMENT", f"ONLINE PMT FROM {client}",
                                   f"ACH DEP {client} INV {rng.randint(1000, 9999)}"])
                add(dd, desc, _amount(rng, 300, 4800), "income")
            else:
                add(dd, f"{rng.choice(INCOME_TEXT)} {rng.choice(['', f'ID {rng.randint(100000, 999999)}'])}".strip(),
                    _amount(rng, 40, 2200), "income")
        for _ in range(_poisson(rng, 2.2 * volume)):
            text, sign = rng.choice(TRANSFER_TEXT)
            add(rand_day(y, mo), text, sign * round(_amount(rng, 100, 4000), -1), "transfers")
        for _ in range(_poisson(rng, 1.8 * volume)):
            text = rng.choice(DRAW_TEXT)
            amt = round(_amount(rng, 60, 400), -1) if "ATM" in text else round(_amount(rng, 300, 3000), -1)
            add(rand_day(y, mo), text, -amt, "owner_draw")
        for _ in range(_poisson(rng, 0.6 * volume)):
            add(rand_day(y, mo), rng.choice(FEE_TEXT[1:]), -rng.choice([2.5, 3.0, 5.0, 12.0, 25.0, 30.0, 35.0]),
                "bank_fees")
        if rng.random() < 0.35 * volume:
            add(rand_day(y, mo), rng.choice(TAX_TEXT), -_amount(rng, 25, 900), "taxes_licenses")

    # Refunds: a later credit from the same merchant, same category.
    refunds = []
    for t in out:
        if t.amount < 0 and t.category in POOLS and t.category not in ("rent", "utilities", "insurance") \
                and rng.random() < 0.03:
            d = t.date + dt.timedelta(days=rng.randint(2, 20))
            refunds.append(Txn(d, f"REFUND {t.description}" if rng.random() < 0.5 else f"RETURN CREDIT {t.description}",
                               round(-t.amount * rng.choice([1.0, 1.0, 0.5]), 2), category=t.category))
    out += [r for r in refunds if r.date <= end]

    # Label noise: a small share of rows carry a wrong label, as hand-labeled books do.
    cats = sorted(POOLS) + ["income", "transfers", "owner_draw", "bank_fees", "taxes_licenses"]
    for t in out:
        if rng.random() < label_noise:
            t.category = rng.choice([c for c in cats if c != t.category])

    out.sort(key=lambda t: (t.date, t.description, t.amount))
    bal = 25_000.0
    for t in out:
        bal += t.amount
        t.balance = round(bal, 2)
    return assign_ids(out)


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    k, p, L = 0, 1.0, math.exp(-lam)
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1


def write_labeled_csv(txns: list[Txn], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "description", "amount", "balance", "category"])
        for t in txns:
            w.writerow([t.date.isoformat(), t.description, f"{t.amount:.2f}", f"{t.balance:.2f}", t.category])


def write_bank_export(txns: list[Txn], path: str | Path) -> None:
    """A different layout on purpose: preamble lines, US dates, split debit and credit columns."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fh.write("Account Name:,Demo Business Checking\nAccount Number:,XXXXXX000123\n\n")
        w = csv.writer(fh)
        w.writerow(["Posting Date", "Description", "Debit", "Credit", "Balance"])
        for t in txns:
            w.writerow([t.date.strftime("%m/%d/%Y"), t.description, f"{-t.amount:.2f}" if t.amount < 0 else "",
                        f"{t.amount:.2f}" if t.amount > 0 else "", f"{t.balance:,.2f}"])


def write_all(out_dir: str | Path, months: int = 24, seed: int = 7) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    txns = generate(months=months, seed=seed)
    paths = {"labeled": out / "transactions_labeled.csv", "bank_csv": out / "bank_export.csv",
             "ofx": out / "statement.ofx"}
    write_labeled_csv(txns, paths["labeled"])
    write_bank_export(txns, paths["bank_csv"])
    paths["ofx"].write_text(write_ofx(txns, start_balance=25_000.0), encoding="utf-8")
    return paths
