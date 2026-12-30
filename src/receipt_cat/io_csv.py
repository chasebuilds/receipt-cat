"""Bank CSV reader with dialect sniffing and column-layout detection.

Banks disagree on everything: delimiter, header names, date format, one signed amount
column versus separate debit and credit columns, a preamble of account details above the
header, or no header at all. `detect_layout` works that out from the rows; a mapping
override wins over anything it guesses.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .txn import Txn, assign_ids

FIELDS = ("date", "description", "amount", "debit", "credit", "balance", "type", "category")

SYNONYMS: dict[str, tuple[str, ...]] = {
    "date": ("date", "posting date", "posted date", "post date", "transaction date", "trans date", "effective date",
             "booking date", "value date"),
    "description": ("description", "transaction description", "payee", "merchant", "details", "name", "narrative",
                    "memo", "transaction details"),
    "amount": ("amount", "transaction amount", "amt", "amount usd", "net amount"),
    "debit": ("debit", "debits", "withdrawal", "withdrawals", "money out", "debit amount", "paid out", "outflow"),
    "credit": ("credit", "credits", "deposit", "deposits", "money in", "credit amount", "paid in", "inflow"),
    "balance": ("balance", "running balance", "ledger balance", "available balance", "running bal"),
    "type": ("type", "transaction type", "dr cr", "cr dr", "debit credit"),
    "category": ("category", "label", "true category"),
}

DATE_FORMATS = (
    "%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%d/%m/%Y", "%d/%m/%y", "%Y/%m/%d", "%m-%d-%Y", "%m-%d-%y",
    "%d-%m-%Y", "%d %b %Y", "%b %d %Y", "%b %d, %Y", "%d-%b-%Y", "%d-%b-%y", "%Y%m%d",
)
DEBIT_WORDS = {"debit", "dr", "withdrawal", "dbt", "d"}


@dataclass
class Layout:
    delimiter: str = ","
    header_row: int | None = 0  # index of the header row, None when the file has no header
    columns: dict[str, int] = field(default_factory=dict)  # field -> column index
    date_format: str = "%Y-%m-%d"
    headers: list[str] = field(default_factory=list)

    def describe(self) -> str:
        cols = ", ".join(f"{k}={self.headers[v] if v < len(self.headers) else v}" for k, v in self.columns.items())
        hdr = "no header" if self.header_row is None else f"header at row {self.header_row}"
        return f"delimiter={self.delimiter!r}, {hdr}, date format {self.date_format}, columns: {cols}"


def _norm_header(h: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", h.lower())).strip()


def parse_amount(text: str) -> float | None:
    """Parse US-style money text: $1,234.56, (12.00), 12.00-, -12.00, 12.00 CR / DR."""
    s = text.strip()
    if not s:
        return None
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg, s = True, s[1:-1].strip()
    up = s.upper()
    if up.endswith("CR"):
        s = s[:-2].strip()
    elif up.endswith("DR"):
        neg, s = not neg, s[:-2].strip()
    if s.endswith("-"):
        neg, s = not neg, s[:-1].strip()
    # Decimal commas ("1.234,56", "12,50") are a European convention this reader does not guess at.
    if re.search(r",\d{1,2}$", s) or ("," in s and "." in s and s.rfind(",") > s.rfind(".")):
        return None
    s = s.replace("$", "").replace(",", "").replace(" ", "")
    if s.startswith("-"):
        neg, s = not neg, s[1:]
    elif s.startswith("+"):
        s = s[1:]
    if s.startswith("$"):
        s = s[1:]
    if not re.fullmatch(r"\d+(\.\d+)?|\.\d+", s):
        return None
    v = float(s)
    return -v if neg else v


def parse_date(text: str, fmt: str) -> dt.date | None:
    try:
        return dt.datetime.strptime(text.strip(), fmt).date()
    except ValueError:
        return None


def detect_date_format(values: list[str], min_share: float = 0.9) -> str | None:
    """Format (US month-first preferred on ties) that parses the most sample values, at least 90%."""
    vals = [v.strip() for v in values if v.strip()]
    if not vals:
        return None
    best, best_share = None, 0.0
    for fmt in DATE_FORMATS:
        share = sum(parse_date(v, fmt) is not None for v in vals) / len(vals)
        if share > best_share:
            best, best_share = fmt, share
    # Tolerate a stray footer or total line, but not a column that is mostly something else.
    return best if best_share >= min_share else None


def sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:40])
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        counts = {d: sample.count(d) for d in ",;\t|"}
        return max(counts, key=counts.get) if any(counts.values()) else ","


def _match_header(cells: list[str]) -> dict[str, int]:
    """Map fields to columns by header text: exact synonym first, then substring."""
    normed = [_norm_header(c) for c in cells]
    found: dict[str, int] = {}
    used: set[int] = set()
    for exact in (True, False):
        for fld in FIELDS:
            if fld in found:
                continue
            for syn in SYNONYMS[fld]:
                hit = next((i for i, h in enumerate(normed) if i not in used and h
                            and (h == syn if exact else re.search(rf"\b{re.escape(syn)}\b", h))), None)
                if hit is not None:
                    found[fld] = hit
                    used.add(hit)
                    break
    return found


def _is_header(cells: list[str]) -> bool:
    if any(parse_amount(c) is not None for c in cells if c.strip()):
        return False
    if any(detect_date_format([c]) for c in cells if c.strip()):
        return False
    m = _match_header(cells)
    return "date" in m and ("amount" in m or "debit" in m or "credit" in m)


def _infer_headerless(rows: list[list[str]]) -> tuple[dict[str, int], str]:
    """Guess columns from content: a date column, numeric columns, and the longest text column."""
    sample = rows[:200]
    ncol = Counter(len(r) for r in sample).most_common(1)[0][0]
    sample = [r for r in sample if len(r) == ncol]
    cols = [[r[i] for r in sample] for i in range(ncol)]
    date_col, date_fmt = None, None
    for i, col in enumerate(cols):
        fmt = detect_date_format(col)
        if fmt:
            date_col, date_fmt = i, fmt
            break
    if date_col is None:
        raise ValueError("could not find a date column; pass a mapping override")
    numeric = []
    for i, col in enumerate(cols):
        if i == date_col:
            continue
        filled = [c for c in col if c.strip()]
        if filled and sum(parse_amount(c) is not None for c in filled) >= 0.9 * len(filled):
            numeric.append(i)
    text_cols = [i for i in range(ncol) if i != date_col and i not in numeric]
    if not text_cols or not numeric:
        raise ValueError("could not find description and amount columns; pass a mapping override")
    desc = max(text_cols, key=lambda i: sum(len(c) for c in cols[i]))
    out = {"date": date_col, "description": desc}

    def one_blank(a: int, b: int) -> bool:
        exclusive = sum(bool(cols[a][k].strip()) != bool(cols[b][k].strip()) for k in range(len(sample)))
        return exclusive >= 0.8 * len(sample)

    if len(numeric) >= 2 and one_blank(numeric[0], numeric[1]):
        out["debit"], out["credit"] = numeric[0], numeric[1]
        if len(numeric) >= 3:
            out["balance"] = numeric[2]
    else:
        out["amount"] = numeric[0]
        if len(numeric) >= 2:
            out["balance"] = numeric[-1]
    return out, date_fmt


def detect_layout(rows: list[list[str]], delimiter: str = ",", mapping: dict[str, str | int] | None = None,
                  date_format: str | None = None) -> Layout:
    """Find the header (skipping any preamble), map columns to fields and pick the date format."""
    header_row = next((i for i, r in enumerate(rows[:20]) if _is_header(r)), None)
    named = [_norm_header(str(v)) for v in (mapping or {}).values() if not str(v).isdigit()]
    if header_row is None and named:
        header_row = next((i for i, r in enumerate(rows[:20]) if set(named) <= {_norm_header(c) for c in r}), None)
    if header_row is not None:
        headers = rows[header_row]
        columns = _match_header(headers)
        body = rows[header_row + 1:]
    else:
        headers = []
        ncol = Counter(len(r) for r in rows[:200]).most_common(1)[0][0]
        body = [r for r in rows if len(r) == ncol]
        columns, _ = _infer_headerless(body)
    for fld, col in (mapping or {}).items():
        if fld not in FIELDS:
            raise ValueError(f"unknown field {fld!r} in mapping; use one of {', '.join(FIELDS)}")
        if isinstance(col, int) or str(col).isdigit():
            columns[fld] = int(col)
        else:
            normed = [_norm_header(h) for h in headers]
            if _norm_header(str(col)) not in normed:
                raise ValueError(f"mapping column {col!r} not found in header {headers}")
            columns[fld] = normed.index(_norm_header(str(col)))
    if "date" not in columns or "description" not in columns:
        raise ValueError("layout needs date and description columns; pass a mapping override")
    if not ({"amount", "debit", "credit"} & columns.keys()):
        raise ValueError("layout needs an amount column or debit/credit columns; pass a mapping override")
    if date_format is None:
        dcol = columns["date"]
        # Under a known header the column is a date column, so footers and totals may make up more of a short file.
        date_format = detect_date_format([r[dcol] for r in body[:300] if len(r) > dcol],
                                         0.5 if header_row is not None else 0.9)
        if date_format is None:
            raise ValueError("could not detect the date format; pass --date-format")
    return Layout(delimiter=delimiter, header_row=header_row, columns=columns, date_format=date_format,
                  headers=list(headers))


def _cell(row: list[str], layout: Layout, fld: str) -> str:
    i = layout.columns.get(fld)
    return row[i] if i is not None and i < len(row) else ""


def rows_to_txns(rows: list[list[str]], layout: Layout) -> list[Txn]:
    start = 0 if layout.header_row is None else layout.header_row + 1
    out: list[Txn] = []
    for row in rows[start:]:
        if not any(c.strip() for c in row):
            continue
        date = parse_date(_cell(row, layout, "date"), layout.date_format)
        if date is None:
            continue  # footer lines, totals, page breaks
        if "amount" in layout.columns:
            amount = parse_amount(_cell(row, layout, "amount"))
            kind = _cell(row, layout, "type").strip().lower()
            if amount is not None and amount > 0 and kind in DEBIT_WORDS:
                amount = -amount
        else:
            debit = parse_amount(_cell(row, layout, "debit"))
            credit = parse_amount(_cell(row, layout, "credit"))
            if debit is None and credit is None:
                continue
            amount = abs(credit or 0.0) - abs(debit or 0.0)
        if amount is None:
            continue
        cat = _cell(row, layout, "category").strip() or None
        out.append(Txn(date=date, description=" ".join(_cell(row, layout, "description").split()),
                       amount=round(amount, 2), balance=parse_amount(_cell(row, layout, "balance")), category=cat))
    return out


def read_text(path: str | Path) -> str:
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def parse_csv_text(text: str, mapping: dict[str, str | int] | None = None,
                   date_format: str | None = None) -> tuple[list[Txn], Layout]:
    delim = sniff_delimiter(text)
    rows = [r for r in csv.reader(io.StringIO(text), delimiter=delim)]
    layout = detect_layout(rows, delim, mapping, date_format)
    return assign_ids(rows_to_txns(rows, layout)), layout


def read_csv(path: str | Path, mapping: dict[str, str | int] | None = None,
             date_format: str | None = None) -> tuple[list[Txn], Layout]:
    return parse_csv_text(read_text(path), mapping, date_format)


def parse_mapping(spec: str | None) -> dict[str, str | int] | None:
    """`date=Posted,description=Payee,amount=3` -> dict."""
    if not spec:
        return None
    out: dict[str, str | int] = {}
    for part in spec.split(","):
        if not part.strip():
            continue
        if "=" not in part:
            raise ValueError(f"bad mapping entry {part!r}; expected field=column")
        k, v = part.split("=", 1)
        if not k.strip() or not v.strip():
            raise ValueError(f"bad mapping entry {part!r}; field and column must both be set")
        out[k.strip().lower()] = int(v) if v.strip().isdigit() else v.strip()
    return out
