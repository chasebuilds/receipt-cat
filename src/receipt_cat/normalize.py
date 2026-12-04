"""Merchant-name cleaning.

Raw bank descriptors bury the merchant under card-network noise:

    POS DEBIT 04/12 BRIGHTLINE COFFEE #1042  LAKEVIEW OH XXXX0001 REF#88213345
    -> Brightline Coffee

`clean_descriptor` strips point-of-sale prefixes, processor prefixes, dates, card suffixes,
store numbers, reference ids, phone numbers and the city/state tail. `canonical_merchant`
then drops company suffixes, applies user aliases and title-cases the result.
"""

from __future__ import annotations

import re

US_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA",
    "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR",
    "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "PR",
}
# State codes that are also common words or suffixes ("ACME CO", "PAY IN"); only stripped after a comma.
AMBIGUOUS_STATES = {"CO", "IN", "ME", "OR", "OK", "HI", "DE", "LA"}

_PREFIXES = [
    r"(?:REFUND|RETURN CREDIT|RETURN|MERCHANDISE RETURN|CREDIT VOUCHER)",
    r"POS (?:DEBIT|PURCHASE|PUR|WITHDRAWAL|TRANSACTION)",
    r"DEBIT CARD (?:PURCHASE|PURCH|DEBIT)",
    r"DBT CRD(?: \d{3,4})?",
    r"CHECK ?CARD(?: \d{4})?",
    r"VISA (?:DEBIT|PURCHASE|CHECK CARD)",
    r"MC (?:DEBIT|PURCHASE)",
    r"(?:RECURRING )?PURCHASE(?: AUTHORIZED)?(?: ON)?(?: \d{1,2}/\d{1,2}(?:/\d{2,4})?)?",
    r"RECURRING (?:PAYMENT|PMT|DEBIT|CHARGE)(?: AUTHORIZED ON \d{1,2}/\d{1,2})?",
    r"ACH (?:DEBIT|CREDIT|PMT|PAYMENT|DEP|DEPOSIT|WITHDRAWAL)",
    r"ELECTRONIC (?:PAYMENT|WITHDRAWAL|DEPOSIT|PMT)",
    r"PREAUTHORIZED (?:DEBIT|CREDIT|PAYMENT)",
    r"(?:ONLINE|WEB|BILL) (?:PMT|PAYMENT)",
    r"PAYMENT TO",
    r"CARD PURCHASE(?: WITH PIN)?",
    r"\d{1,2}/\d{1,2}(?:/\d{2,4})?",
]
_PREFIX_RE = re.compile(r"^(?:" + "|".join(_PREFIXES) + r")\b[\s:-]*")
# Payment-processor style prefixes: two or three letters and an asterisk, e.g. "SQ *", "TST*", "SP *".
_PROCESSOR_RE = re.compile(r"^[A-Z]{2,4} ?\* ?")
_INNER_STAR_RE = re.compile(r"(?<=[A-Z0-9])\*(?=[A-Z0-9])")

_NOISE = [
    r"\b(?:X{2,}|\*{2,})[X*]*\d{2,6}\b",  # masked card or account suffix
    r"\bCARD(?: NO\.?| ENDING(?: IN)?)?\s*\d{4}\b",
    r"\b(?:(?:WEB|PPD|CCD|TEL) ID|REF|REF#|REF NO|REFERENCE|ID|CONF|CONFIRMATION|TRACE|AUTH|TXN|TRN|SEQ|INV|INVOICE)"
    r"\s*(?:#|:|NO\.?)?\s*[A-Z0-9-]*\d[A-Z0-9-]{2,}\b",
    r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b",  # phone
    r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b",  # date stamp
    r"\b\d{1,2}:\d{2}(?::\d{2})?(?: ?[AP]M)?\b",  # time stamp
    r"#\s*[A-Z]?\d+\b",  # store number "#1042"
    r"\bSTORE\s*(?:NO\.?|#)?\s*\d+\b",
    r"\b[A-Z]*\d{4,}[A-Z0-9]*\b",  # long ids with 4+ digits
    r"\b\d{3,}\b",  # bare store numbers "0193"
]
_NOISE_RE = [re.compile(p) for p in _NOISE]
_COMPANY_SUFFIX_RE = re.compile(r"\b(?:INC|LLC|L L C|LTD|CORP|CORPORATION|CO|COMPANY|PLLC|LLP)\.?$")
# Billing filler that trails the merchant name: "METRO ELECTRIC BILL PMT" -> "METRO ELECTRIC".
_TRAILING_FILLER_RE = re.compile(
    r"(?: (?:BILL PMT|BILL PAYMENT|PMT|PAYMENT|AUTOPAY|AUTO PAY|PREMIUM|ANNUAL|RECURRING))+$")
_KEEP_UPPER = {"CPA", "HVAC", "LLC", "IRS", "ATM", "ACH", "USA", "IO", "TV", "PC", "IT"}


def _strip_prefixes(s: str) -> str:
    while True:
        new = _PREFIX_RE.sub("", s, count=1)
        new = _PROCESSOR_RE.sub("", new, count=1)
        if new == s:
            return s
        s = new.strip()


def _strip_location(s: str) -> str:
    """Drop a trailing "CITY ST" or "CITY, ST" tail.

    Without a separator we cannot see where a city name starts, so one word is assumed.
    """
    m = re.search(r"(,?)\s+([A-Z]{2})$", s)
    if not m or m.group(2) not in US_STATES:
        return s
    if m.group(2) in AMBIGUOUS_STATES and not m.group(1):
        return s
    words = s[: m.start()].rstrip(" ,").split()
    if not words:
        return s
    return " ".join(words[:-1] if len(words) >= 2 else words)


def clean_descriptor(raw: str) -> str:
    """Return the merchant part of a raw bank descriptor, upper case."""
    s = raw.upper().replace("\t", " ")
    s = re.sub(r"[^\x20-\x7E]", " ", s)
    s = _strip_prefixes(" ".join(s.split()) if "  " not in s else s.strip())
    # Banks often pad the merchant field and then print the location: remember a wide gap.
    gap = re.search(r"\S {2,}(\S[^ ]*(?: \S+)*)$", s)
    if gap:
        head, tail = s[: gap.start(1)].rstrip(), gap.group(1)
        tail_clean = tail
        for rx in _NOISE_RE:
            tail_clean = rx.sub(" ", tail_clean)
        tail_words = tail_clean.split()
        if tail_words and tail_words[-1] in US_STATES and len(tail_words) <= 4:
            s = head
        else:
            s = f"{head} {tail}"
    s = _INNER_STAR_RE.sub(" ", s)
    for rx in _NOISE_RE:
        s = rx.sub(" ", s)
    s = re.sub(r"[^A-Z0-9&',./ -]", " ", s).replace(" ,", ",")
    s = " ".join(s.split()).strip(" .-/")
    s = _strip_location(s)
    s = _strip_prefixes(s)
    return " ".join(s.split()).strip(" .-/,")


def canonical_merchant(raw: str, aliases: dict[str, str] | None = None) -> str:
    """Clean a descriptor into a display merchant name, applying user aliases first."""
    s = clean_descriptor(raw)
    for pat, name in (aliases or {}).items():
        if s.startswith(pat.upper()) or pat.upper() in raw.upper():
            return name
    prev = None
    while prev != s:
        prev = s
        s = _COMPANY_SUFFIX_RE.sub("", s).strip(" ,.")
        s = _TRAILING_FILLER_RE.sub("", s).strip(" ,.") or s
    if not s:
        return "Unknown"
    return " ".join(w if w in _KEEP_UPPER else (w.lower() if w.startswith(".") else w.capitalize()) for w in s.split())


def merchant_key(raw: str, aliases: dict[str, str] | None = None) -> str:
    """Grouping key: canonical merchant, upper case, letters and digits only."""
    return re.sub(r"[^A-Z0-9]+", " ", canonical_merchant(raw, aliases).upper()).strip()
