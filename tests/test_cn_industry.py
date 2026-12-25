"""Offline industry inclusion and data isolation."""
import pandas as pd
import pytest
from scripts.cn_industry import GROUPS, intervals, snapshot


def history():
    records = pd.DataFrame({
        "code": ["000001","000001","000002"],
        "industry": ["金属","能源","医药"],
        "detail": ["钢铁","煤炭","医药生物"],
        "industry_code": ["801040.SI","801950.SI","801150.SI"],
        "start": pd.to_datetime(["2020-01-01","2021-06-01","2021-05-20"]),
        "end": pd.to_datetime(["2021-05-31","2099-12-31","2021-05-30"]),
    })
    return records


def test_effective_intervals_and_no_current_labels_or_future_fields():
    records = history()
    day = pd.Timestamp("2021-06-01")
    full = snapshot(records,day)
    assert full.industry.tolist()==["金属"]
    assert set(full.columns).isdisjoint(["start","end"])
    assert full.available_date.eq(day).all()
    assert full.snapshot_date.eq(day-pd.Timedelta(days=1)).all()
    assert str(full.available_date.dtype)=="datetime64[ns]"
    pd.testing.assert_frame_equal(full, snapshot(records[records.start<day],day))
    changed = snapshot(records,pd.Timestamp("2021-07-01"))
    assert changed.industry.tolist()==["能源"]


def test_overlaps_stale_data_and_changed_payload_rejected():
    frame = history()
    frame.loc[0,"end"]=pd.Timestamp("2021-07-10")
    with pytest.raises(ValueError,match="ambiguous"):
        snapshot(frame,pd.Timestamp("2021-07-01"))
    with pytest.raises(ValueError,match="beyond"):
        snapshot(frame,pd.Timestamp("2026-11-01"))
    with pytest.raises(ValueError,match="fingerprint"):
        intervals(b"changed")


def test_fixed_sector_grouping_has_no_duplicate_subsectors():
    labels = [k for group in GROUPS.values() for k in group]
    assert len(GROUPS)==20
    assert len(set(labels))==len(labels)==31
