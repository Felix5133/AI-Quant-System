"""Synthetic disclosures only. No requests to market or trading endpoints."""
import pandas as pd
import pytest

from scripts import cn_financial, r3_filings as filings
from scripts.cn_selection import attach
from scripts.r3_study import exact


def earnings():
    return pd.DataFrame([dict(code="600001", report_date=pd.Timestamp("2026-09-30"),
        notice_date=pd.Timestamp("2026-10-20"), update_date=pd.Timestamp("2026-10-21"),
        entry_date=pd.Timestamp("2026-10-22"), bps=3., report_shares=100., profit=42.)])


def cash(value=120.):
    return pd.DataFrame([dict(SECUCODE="600001.SH", REPORT_DATE="2026-09-30",
        NOTICE_DATE="2026-10-24", NETCASH_OPERATE=value, UPDATE_DATE="2026-10-30",
        NETCASH_OPERATE_PK=98.)])


def test_period_shares_allow_october_notice_but_not_later_events(monkeypatch):
    # Same-day notice is known by statement availability. Never use a later
    # effective date, or a later notice even if recorded by cash availability.
    history = pd.DataFrame(dict(SECUCODE=["600001.SH"]*4, TOTAL_SHARES=[105,110,120,130],
        TOTAL_A_SHARES=[100]*4, IS_USE=[1]*4,
        END_DATE=["2026-09-22","2026-09-29","2026-09-30","2026-10-01"],
        NOTICE_DATE=["2026-09-25","2026-10-22","2026-10-23","2026-10-02"]))
    monkeypatch.setattr(cn_financial, "read_year", lambda *a, **k: history)
    reports = pd.concat([earnings(), earnings().assign(code="000002", report_shares=50.)])
    data = filings.combine(reports,cash(),cash())
    amended = filings._current_books(data, filings.ROOT)
    assert amended.report_shares.tolist() == [50, 110]
    assert amended.book.tolist() == [150, 330]
    assert amended.available_date.iloc[1] == pd.Timestamp("2026-10-24")
    assert data.report_shares.tolist() == [50, 100]


@pytest.mark.parametrize("last", ["notice_date", "update_date", "entry_date", "cash_date"])
def test_latest_input_wins_and_same_day_signal_excludes_it(last):
    date = pd.Timestamp("2026-10-31")
    report, direct = earnings(), cash(-6.)
    if last == "cash_date":
        direct["NOTICE_DATE"] = date
    else:
        report[last] = date
    data = filings.combine(report, direct, cash())
    assert data.available_date.iloc[0] == date
    assert data.cash_source.iloc[0] == "DMSK"
    signals = pd.DataFrame(dict(code="600001", date=pd.date_range(date, periods=2)))
    sample = attach(signals, data, "report_date", ["cash"])
    assert pd.isna(sample.cash.iloc[0])
    assert sample.cash.iloc[1] == -6.


def test_f10_cash_uses_late_update_and_missing_cash_stays_missing():
    fallback = filings.combine(earnings(), cash(None), cash())
    assert fallback.cash.iloc[0] == 98
    assert fallback.cash_source.iloc[0] == "F10"
    assert fallback.available_date.iloc[0] == pd.Timestamp("2026-10-30")
    absent = filings.combine(earnings(), cash(None), cash().assign(NETCASH_OPERATE_PK=None))
    assert absent[["cash","cash_source","cash_date"]].isna().all().all()
    zero = filings.combine(earnings(), cash(0.), cash())
    assert zero.cash.iloc[0] == 0 and zero.cash_source.iloc[0] == "DMSK"


@pytest.mark.parametrize("field,value", [("NOTICE_DATE", "2026-09-30"),
    ("NOTICE_DATE", None), ("NETCASH_OPERATE", float("inf"))])
def test_invalid_cash_fails_closed(field, value):
    with pytest.raises(ValueError, match="invalid or ambiguous"):
        filings.combine(earnings(), cash().assign(**{field:value}), cash())


def test_duplicate_cash_and_undated_revision_fail_closed():
    with pytest.raises(ValueError, match="ambiguous"):
        filings.combine(earnings(), pd.concat([cash(), cash()]), cash())
    with pytest.raises(ValueError, match="undated"):
        filings.combine(earnings(), cash(None), cash().assign(UPDATE_DATE=None))


def test_trailing_year_waits_for_all_components_including_old_revision():
    data = pd.DataFrame(dict(code="600001", book=[100,120,130],
        report_date=pd.to_datetime(["2025-09-30","2025-12-31","2026-09-30"]),
        available_date=pd.to_datetime(["2026-11-06","2026-04-30","2026-10-30"]),
        cash=[10,12,18], profit=[5,8,7]))
    signals = pd.DataFrame(dict(code="600001", date=pd.date_range("2026-11-06", periods=2)))
    sample = attach(signals, exact(data,False), "report_date", ["cash","profit","book"])
    assert sample.cash.tolist() == [12,20]
    assert sample.profit.tolist() == [8,10]
    assert sample.book.tolist() == [120,130]
    missing = exact(data.iloc[1:],False)
    assert missing.report_date.tolist() == [pd.Timestamp("2025-12-31")]
