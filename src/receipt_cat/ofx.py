"""A small OFX/QFX reader for both SGML (OFX 1.x) and XML (OFX 2.x).

OFX 1.x is SGML: leaf elements usually have no closing tag (`<TRNAMT>-12.50`), aggregates do
(`<STMTTRN> ... </STMTTRN>`). OFX 2.x is well-formed XML. One tokenizer handles both:
an open tag followed by text is a leaf, an open tag followed by another tag opens an aggregate,
and a closing tag pops back to its matching aggregate (or is ignored when it closes a leaf).
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from pathlib import Path

from .txn import Txn, assign_ids

_TOKEN = re.compile(r"<(/?)([A-Za-z0-9_.]+)\s*>([^<]*)", re.S)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_ENTITIES = {"&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&apos;": "'", "&nbsp;": " "}

# Elements that never contain children; an empty one must not open an aggregate.
LEAF_TAGS = {
    "TRNTYPE", "DTPOSTED", "DTUSER", "DTAVAIL", "TRNAMT", "FITID", "CORRECTFITID", "CORRECTACTION", "SRVRTID",
    "CHECKNUM", "REFNUM", "SIC", "PAYEEID", "NAME", "EXTDNAME", "MEMO", "CURDEF", "BANKID", "BRANCHID", "ACCTID",
    "ACCTTYPE", "DTSTART", "DTEND", "BALAMT", "DTASOF", "CODE", "SEVERITY", "MESSAGE", "DTSERVER", "LANGUAGE",
    "ORG", "FID", "TRNUID", "CURRATE", "CURSYM", "INTU.BID", "INTU.USERID",
}


@dataclass
class Node:
    tag: str
    text: str | None = None
    children: list[Node] = field(default_factory=list)

    def find_all(self, tag: str) -> list[Node]:
        out = []
        for c in self.children:
            if c.tag == tag:
                out.append(c)
            out.extend(c.find_all(tag))
        return out

    def get(self, tag: str) -> str | None:
        for c in self.children:
            if c.tag == tag and c.text is not None:
                return c.text
        return None


def _unescape(s: str) -> str:
    for k, v in _ENTITIES.items():
        s = s.replace(k, v)
    return s


def parse_tree(text: str) -> Node:
    start = text.upper().find("<OFX>")
    if start < 0:
        raise ValueError("not an OFX document: no <OFX> element")
    body = _COMMENT.sub("", text[start:])
    root = Node("#document")
    stack = [root]
    for m in _TOKEN.finditer(body):
        closing, tag, raw = m.group(1) == "/", m.group(2).upper(), m.group(3)
        if closing:
            for i in range(len(stack) - 1, 0, -1):
                if stack[i].tag == tag:
                    del stack[i:]
                    break
            continue
        value = _unescape(" ".join(raw.split()))
        if value or tag in LEAF_TAGS:
            stack[-1].children.append(Node(tag, value))
        else:
            node = Node(tag)
            stack[-1].children.append(node)
            stack.append(node)
    return root


def parse_ofx_date(s: str) -> dt.date:
    """OFX dates look like 20240115, 20240115120000 or 20240115120000.000[-5:EST]."""
    digits = re.match(r"\s*(\d{8})", s)
    if not digits:
        raise ValueError(f"bad OFX date {s!r}")
    return dt.datetime.strptime(digits.group(1), "%Y%m%d").date()


def _amount(s: str) -> float:
    s = s.strip().replace(" ", "")
    if "," in s and "." not in s:
        s = s.replace(",", ".")
    return float(s.replace(",", ""))


def parse_ofx_text(text: str) -> list[Txn]:
    root = parse_tree(text)
    out: list[Txn] = []
    for st in root.find_all("STMTTRN"):
        posted, amt = st.get("DTPOSTED"), st.get("TRNAMT")
        if not posted or amt is None:
            continue
        name = st.get("NAME") or st.get("EXTDNAME") or ""
        memo = st.get("MEMO") or ""
        desc = name if not memo or memo.upper() in name.upper() else f"{name} {memo}".strip()
        if not desc:
            desc = st.get("TRNTYPE") or "UNKNOWN"
        out.append(Txn(date=parse_ofx_date(posted), description=desc, amount=round(_amount(amt), 2),
                       ref=st.get("FITID") or ""))
    return assign_ids(out)


def read_ofx(path: str | Path) -> list[Txn]:
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    return parse_ofx_text(text)


def write_ofx(txns: list[Txn], acct_id: str = "000123", start_balance: float = 0.0) -> str:
    """Write an OFX 1.02 SGML statement (used by the synthetic data generator)."""
    def d(x: dt.date) -> str:
        return x.strftime("%Y%m%d") + "120000"

    lines = ["OFXHEADER:100", "DATA:OFXSGML", "VERSION:102", "SECURITY:NONE", "ENCODING:USASCII", "CHARSET:1252",
             "COMPRESSION:NONE", "OLDFILEUID:NONE", "NEWFILEUID:NONE", "", "<OFX>", "<SIGNONMSGSRSV1><SONRS>",
             "<STATUS><CODE>0<SEVERITY>INFO</STATUS>", "<DTSERVER>20260101120000", "<LANGUAGE>ENG", "</SONRS>",
             "</SIGNONMSGSRSV1>", "<BANKMSGSRSV1><STMTTRNRS><TRNUID>1<STATUS><CODE>0<SEVERITY>INFO</STATUS>",
             "<STMTRS><CURDEF>USD",
             f"<BANKACCTFROM><BANKID>000000000<ACCTID>{acct_id}<ACCTTYPE>CHECKING</BANKACCTFROM>",
             "<BANKTRANLIST>"]
    if txns:
        lines += [f"<DTSTART>{d(txns[0].date)}", f"<DTEND>{d(txns[-1].date)}"]
    for i, t in enumerate(txns):
        name = " ".join(t.description.split()).replace("&", "&amp;").replace("<", "&lt;")
        cut = len(name) if len(name) <= 32 else (name.rfind(" ", 0, 33) if name.rfind(" ", 0, 33) > 0 else 32)
        lines += ["<STMTTRN>", f"<TRNTYPE>{'CREDIT' if t.amount > 0 else 'DEBIT'}", f"<DTPOSTED>{d(t.date)}",
                  f"<TRNAMT>{t.amount:.2f}", f"<FITID>{t.ref or f'F{i:06d}'}", f"<NAME>{name[:cut]}"]
        if name[cut:].strip():
            lines.append(f"<MEMO>{name[cut:].strip()}")
        lines.append("</STMTTRN>")
    bal = start_balance + sum(t.amount for t in txns)
    lines += ["</BANKTRANLIST>", f"<LEDGERBAL><BALAMT>{bal:.2f}<DTASOF>{d(txns[-1].date) if txns else '20260101'}",
              "</LEDGERBAL>", "</STMTRS></STMTTRNRS></BANKMSGSRSV1>", "</OFX>", ""]
    return "\n".join(lines)
