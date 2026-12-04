import datetime as dt

import pytest

from receipt_cat.ofx import parse_ofx_date, parse_ofx_text, parse_tree, write_ofx
from receipt_cat.txn import Txn

SGML = """OFXHEADER:100
DATA:OFXSGML
VERSION:102
CHARSET:1252

<OFX>
<SIGNONMSGSRSV1><SONRS><STATUS><CODE>0<SEVERITY>INFO</STATUS><DTSERVER>20240201</SONRS></SIGNONMSGSRSV1>
<BANKMSGSRSV1><STMTTRNRS><STMTRS><CURDEF>USD
<BANKACCTFROM><BANKID>000000000<ACCTID>000123<ACCTTYPE>CHECKING</BANKACCTFROM>
<BANKTRANLIST>
<STMTTRN>
<TRNTYPE>DEBIT
<DTPOSTED>20240115120000.000[-5:EST]
<TRNAMT>-12.50
<FITID>A1
<NAME>BRIGHTLINE COFFEE #1042
<MEMO>
</STMTTRN>
<STMTTRN>
<TRNTYPE>CREDIT
<DTPOSTED>20240116
<TRNAMT>250.00
<FITID>A2
<NAME>ACH CREDIT NORTHSIDE DENTAL
<MEMO>INV 1042
</STMTTRN>
<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>20240117<TRNAMT>-5.00<FITID>A3<NAME>PAPER &amp; PEN OUTLET</STMTTRN>
</BANKTRANLIST>
</STMTRS></STMTTRNRS></BANKMSGSRSV1>
</OFX>
"""

XML = """<?xml version="1.0" encoding="UTF-8"?>
<?OFX OFXHEADER="200" VERSION="220"?>
<OFX>
  <CREDITCARDMSGSRSV1><CCSTMTTRNRS><CCSTMTRS>
    <BANKTRANLIST>
      <STMTTRN>
        <TRNTYPE>DEBIT</TRNTYPE>
        <DTPOSTED>20240229</DTPOSTED>
        <TRNAMT>-36.00</TRNAMT>
        <FITID>X1</FITID>
        <NAME>NAMEHARBOR DOMAINS</NAME>
        <MEMO></MEMO>
      </STMTTRN>
      <STMTTRN>
        <TRNTYPE>DEBIT</TRNTYPE>
        <DTPOSTED>20240301</DTPOSTED>
        <TRNAMT>-9.00</TRNAMT>
        <FITID>X2</FITID>
        <NAME>CLOUDNEST</NAME>
        <MEMO>SUBSCRIPTION</MEMO>
      </STMTTRN>
    </BANKTRANLIST>
  </CCSTMTRS></CCSTMTTRNRS></CREDITCARDMSGSRSV1>
</OFX>
"""


def test_sgml_unclosed_leaves():
    txns = parse_ofx_text(SGML)
    assert [t.amount for t in txns] == [-12.5, 250.0, -5.0]
    assert txns[0].date == dt.date(2024, 1, 15)
    assert txns[0].description == "BRIGHTLINE COFFEE #1042"  # empty MEMO does not swallow siblings
    assert txns[1].description == "ACH CREDIT NORTHSIDE DENTAL INV 1042"
    assert txns[2].description == "PAPER & PEN OUTLET"
    assert [t.ref for t in txns] == ["A1", "A2", "A3"]


def test_xml_closed_leaves_and_credit_card_statement():
    txns = parse_ofx_text(XML)
    assert [(t.date, t.amount) for t in txns] == [(dt.date(2024, 2, 29), -36.0), (dt.date(2024, 3, 1), -9.0)]
    assert txns[1].description == "CLOUDNEST SUBSCRIPTION"


def test_tree_shape():
    root = parse_tree(SGML)
    stmt = root.find_all("STMTRS")[0]
    assert stmt.get("CURDEF") == "USD"
    assert root.find_all("BANKACCTFROM")[0].get("ACCTID") == "000123"
    assert len(root.find_all("STMTTRN")) == 3


def test_dates_and_errors():
    assert parse_ofx_date("20241231235959.123[+1:CET]") == dt.date(2024, 12, 31)
    with pytest.raises(ValueError):
        parse_ofx_date("2024")
    with pytest.raises(ValueError):
        parse_ofx_text("<html>not ofx</html>")


def test_write_then_read_roundtrip():
    src = [Txn(dt.date(2024, 1, 31), "PURCHASE AUTHORIZED ON 01/31 COPPER KETTLE BAKERY #88 LAKEVIEW OH", -18.25),
           Txn(dt.date(2024, 2, 1), "MOBILE DEPOSIT", 400.0)]
    back = parse_ofx_text(write_ofx(src))
    assert [(t.date, t.amount, t.description) for t in back] == [(t.date, t.amount, t.description) for t in src]
