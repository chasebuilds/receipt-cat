import pytest

from receipt_cat.normalize import canonical_merchant, clean_descriptor, merchant_key


@pytest.mark.parametrize("raw,expected", [
    ("POS DEBIT 04/12 BRIGHTLINE COFFEE #1042  LAKEVIEW OH XXXX0001 REF#88213345", "Brightline Coffee"),
    ("CHECKCARD 0412 OFFICE SUPPLY DEPOT 0193 OAKDALE TX", "Office Supply Depot"),
    ("SQ *JUNIPER CAFE", "Juniper Cafe"),
    ("TST* RED FERN TAQUERIA 00123 FAIRHAVEN, CO", "Red Fern Taqueria"),
    ("PURCHASE AUTHORIZED ON 05/14 QUICK FUEL 4471 RIVERTON WA CARD 0001", "Quick Fuel"),
    ("DBT CRD 0914 SP * BILLBOARD PROMO #5642", "Billboard Promo"),
    ("ACH DEBIT OAKRIDGE REALTY RENT WEB ID 000123", "Oakridge Realty Rent"),
    ("ACH DEBIT METRO POWER & LIGHT BILL PMT", "Metro Power & Light"),
    ("RECURRING PAYMENT CLOUDNEST SUBSCRIPTION XXXX0001", "Cloudnest Subscription"),
    ("ACME SUPPLY CO", "Acme Supply"),
    ("LEDGERWISE CPA LLC", "Ledgerwise CPA"),
    ("FIX-IT HVAC SERVICE 800-555-0100", "Fix-it HVAC Service"),
    ("MONTHLY SERVICE FEE", "Monthly Service Fee"),
    ("RETURN CREDIT POS DEBIT COPPER KETTLE KITCHEN OAKDALE TX XXXX0001", "Copper Kettle Kitchen"),
    ("RETURNED ITEM FEE", "Returned Item Fee"),
])
def test_canonical_merchant(raw, expected):
    assert canonical_merchant(raw) == expected


def test_ambiguous_state_codes_need_a_comma():
    assert clean_descriptor("PAY IN") == "PAY IN"
    assert clean_descriptor("HARBOR TOOLS SILVERTON, OR") == "HARBOR TOOLS"


def test_same_merchant_different_descriptors_share_a_key():
    variants = [
        "POS PURCHASE BRIGHTLINE COFFEE #1042 LAKEVIEW OH",
        "CHECKCARD 0105 BRIGHTLINE COFFEE #1042  LAKEVIEW OH XXXX0001",
        "brightline coffee",
        "SQ *BRIGHTLINE COFFEE REF#12345678",
    ]
    assert len({merchant_key(v) for v in variants}) == 1


def test_aliases_win():
    assert canonical_merchant("OFC SUPPLY DEPOT 0193", {"OFC SUPPLY": "Office Supply Depot"}) == "Office Supply Depot"


def test_empty_and_noise_only():
    assert canonical_merchant("") == "Unknown"
    assert canonical_merchant("XXXX0001 REF#12345678") == "Unknown"
