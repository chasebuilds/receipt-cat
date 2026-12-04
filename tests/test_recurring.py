import datetime as dt

from receipt_cat.recurring import clamp_date, classify_cadence, detect_recurring, next_date
from receipt_cat.txn import Txn, assign_ids

D = dt.date


def series(desc, dates, amount=-9.0):
    return assign_ids([Txn(d, desc, amount if not callable(amount) else amount(i)) for i, d in enumerate(dates)])


def test_clamp_date_month_ends_and_leap_years():
    assert clamp_date(2024, 2, 31) == D(2024, 2, 29)
    assert clamp_date(2025, 2, 31) == D(2025, 2, 28)
    assert clamp_date(2024, 13, 15) == D(2025, 1, 15)
    assert clamp_date(2024, 0, 31) == D(2023, 12, 31)


def test_month_end_series_is_monthly():
    dates = [clamp_date(2024, m, 31) for m in range(1, 13)]  # 31, 29, 31, 30, ...
    cadence, fit, anchor = classify_cadence(dates)
    assert (cadence, anchor) == ("monthly", 31)
    assert fit == 1.0
    assert next_date(dates[-1], "monthly", anchor) == D(2025, 1, 31)
    assert next_date(D(2025, 1, 31), "monthly", 31) == D(2025, 2, 28)


def test_monthly_with_weekend_drift_across_month_boundary():
    # Due on the 1st; some months post on the last business day before.
    dates = [D(2024, 1, 2), D(2024, 2, 1), D(2024, 2, 29), D(2024, 4, 1), D(2024, 5, 1), D(2024, 5, 31), D(2024, 7, 1)]
    assert classify_cadence(dates)[0] == "monthly"


def test_monthly_tolerates_one_skipped_month():
    dates = [D(2024, m, 14) for m in (1, 2, 3, 5, 6, 7, 8)]
    assert classify_cadence(dates)[0] == "monthly"


def test_feb_29_annual_charge():
    txns = series("CITY BUSINESS LICENSE RENEWAL", [D(2024, 2, 29), D(2025, 2, 28), D(2026, 2, 28)], -150.0)
    [r] = detect_recurring(txns)
    assert r.cadence == "annual"
    assert r.next_expected == "2027-02-28"
    [r2] = detect_recurring(series("CITY BUSINESS LICENSE RENEWAL", [D(2024, 2, 29), D(2025, 2, 28), D(2026, 2, 28),
                                                                       D(2027, 2, 28)], -150.0))
    assert r2.next_expected == "2028-02-29"


def test_weekly_and_biweekly():
    weekly = [D(2024, 1, 5) + dt.timedelta(days=7 * k) for k in range(10)]
    assert classify_cadence(weekly)[0] == "weekly"
    biweekly = [D(2024, 1, 5) + dt.timedelta(days=14 * k + (k % 2)) for k in range(8)]
    assert classify_cadence(biweekly)[0] == "biweekly"


def test_irregular_merchant_is_not_recurring():
    dates = [D(2024, 1, 3), D(2024, 1, 4), D(2024, 1, 20), D(2024, 3, 2), D(2024, 3, 9), D(2024, 6, 30)]
    assert detect_recurring(series("JUNIPER CAFE", dates)) == []


def test_unstable_amounts_are_rejected_stable_band_accepted():
    dates = [D(2024, m, 10) for m in range(1, 9)]
    wild = series("TRI-COUNTY GAS CO", dates, lambda i: -[20, 300, 45, 610, 15, 90, 400, 5][i])
    assert detect_recurring(wild) == []
    steady = series("TRI-COUNTY GAS CO", dates, lambda i: -[80, 84, 78, 91, 76, 83, 80, 87][i])
    [r] = detect_recurring(steady)
    assert r.cadence == "monthly" and r.band_low == 76 and r.band_high == 91


def test_grouping_uses_cleaned_merchant_and_keeps_category():
    dates = [D(2024, m, 3) for m in range(1, 7)]
    tails = ["XXXX0001" if i % 2 else f"REF#1234567{i}" for i in range(6)]
    txns = assign_ids([Txn(d, f"RECURRING PAYMENT CLOUDNEST SUBSCRIPTION {tails[i]}",
                           -15.0, category="software") for i, d in enumerate(dates)])
    [r] = detect_recurring(txns)
    assert r.merchant == "Cloudnest Subscription"
    assert r.category == "software"
    assert r.count == 6


def test_inflows_and_outflows_are_separate_series():
    dates = [D(2024, m, 15) for m in range(1, 7)]
    txns = series("RIVERBEND YOGA", dates, -50.0) + series("RIVERBEND YOGA", [D(2024, 2, 3), D(2024, 5, 20)], 50.0)
    rec = detect_recurring(assign_ids(txns))
    assert len(rec) == 1 and rec[0].typical_amount == -50.0
