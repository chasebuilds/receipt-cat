import datetime as dt

import pytest

from receipt_cat.io_csv import detect_date_format, parse_amount, parse_csv_text, parse_mapping, sniff_delimiter


@pytest.mark.parametrize("text,expected", [
    ("12.50", 12.5), ("-12.50", -12.5), ("$1,234.56", 1234.56), ("(45.00)", -45.0), ("45.00-", -45.0),
    ("10.00 CR", 10.0), ("10.00 DR", -10.0), ("-$3.10", -3.1), ("", None), ("n/a", None), ("+7", 7.0),
    ("1,250", 1250.0), ("1.234,56", None), ("12,50", None),
])
def test_parse_amount(text, expected):
    assert parse_amount(text) == expected


def test_signed_amount_layout():
    text = ("Date,Description,Amount,Balance\n2024-01-03,BRIGHTLINE COFFEE,-4.50,995.50\n"
            "2024-01-04,DEPOSIT,100.00,1095.50\n")
    txns, layout = parse_csv_text(text)
    assert layout.columns == {"date": 0, "description": 1, "amount": 2, "balance": 3}
    assert [t.amount for t in txns] == [-4.5, 100.0]
    assert txns[0].date == dt.date(2024, 1, 3)
    assert txns[1].balance == 1095.5


def test_debit_credit_split_with_preamble_and_us_dates():
    text = ("Account Name:,Demo Checking\nAccount Number:,XXXXXX000123\n\n"
            "Posting Date,Description,Debit,Credit,Balance\n"
            "01/05/2024,OFFICE SUPPLY DEPOT 0193,25.10,,974.90\n"
            "01/06/2024,MOBILE DEPOSIT,,300.00,\"1,274.90\"\n")
    txns, layout = parse_csv_text(text)
    assert layout.header_row == 3
    assert layout.date_format == "%m/%d/%Y"
    assert {"debit", "credit", "balance"} <= layout.columns.keys()
    assert [t.amount for t in txns] == [-25.1, 300.0]
    assert txns[1].balance == 1274.9


def test_semicolon_and_tab_dialects():
    semi = "Date;Payee;Amount\n2024-02-01;JUNIPER CAFE;-8.00\n"
    assert sniff_delimiter(semi) == ";"
    assert parse_csv_text(semi)[0][0].description == "JUNIPER CAFE"
    tab = "Transaction Date\tMemo\tAmount\n2024-02-01\tQUICK FUEL\t-30.00\n2024-02-02\tQUICK FUEL\t-31.00\n"
    assert sniff_delimiter(tab) == "\t"
    txns, _ = parse_csv_text(tab)
    assert [t.amount for t in txns] == [-30.0, -31.0]


def test_headerless_file_is_inferred_from_content():
    text = "\n".join([
        "03/01/2024,ACH DEBIT OAKRIDGE REALTY RENT,1850.00,,8150.00",
        "03/02/2024,POS DEBIT JUNIPER CAFE LAKEVIEW OH,12.40,,8137.60",
        "03/03/2024,MOBILE DEPOSIT,,500.00,8637.60",
        "03/04/2024,QUICK FUEL 4471,40.00,,8597.60",
    ])
    txns, layout = parse_csv_text(text)
    assert layout.header_row is None
    assert layout.columns["date"] == 0 and layout.columns["description"] == 1
    assert layout.columns["debit"] == 2 and layout.columns["credit"] == 3 and layout.columns["balance"] == 4
    assert [t.amount for t in txns] == [-1850.0, -12.4, 500.0, -40.0]


def test_day_first_dates_detected_when_unambiguous():
    assert detect_date_format(["03/01/2024", "25/01/2024"]) == "%d/%m/%Y"
    assert detect_date_format(["03/01/2024", "01/25/2024"]) == "%m/%d/%Y"
    assert detect_date_format(["2024-01-31"]) == "%Y-%m-%d"


def test_type_column_flips_positive_debits():
    text = "Date,Description,Amount,Type\n2024-01-02,CLOUDNEST,9.00,DEBIT\n2024-01-03,CLIENT PAYMENT,90.00,CREDIT\n"
    txns, layout = parse_csv_text(text)
    assert "type" in layout.columns
    assert [t.amount for t in txns] == [-9.0, 90.0]


def test_mapping_override_by_name_and_index():
    text = "When,What,Money\n2024-01-02,QUICK FUEL,-20.00\n"
    with pytest.raises(ValueError):
        parse_csv_text(text)
    txns, layout = parse_csv_text(text, parse_mapping("date=When,description=What,amount=2"))
    assert layout.columns == {"date": 0, "description": 1, "amount": 2}
    assert txns[0].amount == -20.0


def test_bad_mapping_reports_column():
    with pytest.raises(ValueError, match="not found"):
        parse_csv_text("Date,Description,Amount\n2024-01-02,X,1\n", {"amount": "Nope"})


def test_footer_and_blank_rows_skipped():
    text = "Date,Description,Amount\n2024-01-02,QUICK FUEL,-20.00\n\nTotal,,-20.00\n"
    txns, _ = parse_csv_text(text)
    assert len(txns) == 1


def test_parse_mapping_tolerates_stray_commas_and_rejects_blank_sides():
    assert parse_mapping("date=When, ,amount=2,") == {"date": "When", "amount": 2}
    for bad in ("date=", "=When", "date"):
        try:
            parse_mapping(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} should be rejected")
