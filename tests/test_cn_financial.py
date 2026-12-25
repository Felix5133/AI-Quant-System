"""Synthetic failure and point-in-time tests. No external data required."""
import json
from hashlib import sha256

import pandas as pd
import pytest

from scripts import cn_financial as finance


def test_offline_read_refuses_missing_changed_or_mismatched_snapshot(tmp_path):
    path = tmp_path / "page.json"
    with pytest.raises(FileNotFoundError):
        finance.read_page(path, "expected", False)
    body = '{"result":{"count":1}}'
    page = dict(url="expected", body=body, sha256=sha256(body.encode()).hexdigest())
    path.write_text(json.dumps(page), encoding="utf8")
    assert finance.read_page(path, "expected", False) == {"count":1}
    with pytest.raises(ValueError):
        finance.read_page(path, "other", False)
    path.write_text(json.dumps(dict(page, body=body.replace("1", "2"))), encoding="utf8")
    with pytest.raises(ValueError):
        finance.read_page(path, "expected", False)


def test_pagination_drift_stops_ingestion(monkeypatch):
    replies = iter([dict(pages=2, count=2, data=[{}]), dict(pages=2, count=3, data=[{}])])
    monkeypatch.setattr(finance, "read_page", lambda *args: next(replies))
    with pytest.raises(ValueError, match="page drift"):
        finance.read_year("shares", 2019)


def _shares():
    return pd.DataFrame(dict(code=["000005"]*5, shares=[100, 125, 150, 200, 250],
        a_shares=[100, 125, 150, 200, 250], is_use=["0"]*5,
        end_date=pd.to_datetime(["2019-03-31", "2019-06-30", "2019-12-30", "2019-12-31", "2020-02-01"]),
        notice_date=pd.to_datetime(["2019-02-01", "2019-04-30", "2019-06-30", "2020-06-30", "2020-02-05"])))


def test_historical_shares_keep_delisted_names_and_ignore_late_old_period(monkeypatch):
    monkeypatch.setattr(finance, "_history", lambda *args: _shares())
    history = finance.load_shares()
    assert history.shares.tolist() == [100, 125, 150, 250]
    assert history.available_date.iloc[0] == pd.Timestamp("2019-03-31")
    assert history.available_date.iloc[-1] == pd.Timestamp("2020-02-05")


def test_report_equity_excludes_future_issues_and_late_announcements(monkeypatch):
    monkeypatch.setattr(finance, "_history", lambda *args: _shares())
    events = finance._share_events(None)
    table = pd.DataFrame(dict(code=["000005"], report_date=[pd.Timestamp("2019-12-31")],
        notice_date=[pd.Timestamp("2020-03-01")], update_date=[pd.Timestamp("2020-04-01")],
        entry_date=[pd.Timestamp("2020-05-01")], report_shares=[float("nan")]))
    # A second company has a report-level share count but no historical share records.
    table = pd.concat([table, table.assign(code="000006", report_shares=75.)], ignore_index=True)
    early = finance._annual_events(table, events)
    assert early.available_date.iloc[0] == pd.Timestamp("2020-05-01")
    assert early.report_shares.tolist() == [150, 75]
    later = finance._annual_events(table.assign(entry_date=pd.NaT, update_date=pd.Timestamp("2020-07-01")), events)
    assert later.available_date.iloc[0] == pd.Timestamp("2020-07-01")
    assert later.report_shares.tolist() == [200, 75]


def test_external_embargo_needs_original_reports(monkeypatch):
    def history(kind, root):
        if kind == "shares":
            return _shares()
        annual = kind == "annual"
        return pd.DataFrame(dict(code=["000005"],
            report_date=[pd.Timestamp("2019-12-31" if annual else "2020-12-31")],
            notice_date=[pd.Timestamp("2020-02-01" if annual else "2021-02-01")],
            update_date=[pd.Timestamp("2021-04-01" if annual else "2021-03-01")],
            entry_date=[pd.NaT], report_shares=[100]))

    monkeypatch.setattr(finance, "_history", history)
    assert finance.load_financial().report_date.dt.year.tolist() == [2020]
    assert finance.load_financial(all_reports=True).report_date.dt.year.tolist() == [2020, 2019]
