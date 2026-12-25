"""Synthetic as-of and failure tests. No downloads or trading."""
from hashlib import sha256
import json

import pandas as pd
import pytest

from scripts import cn_quarter as quarter


def _table():
    return pd.DataFrame([dict(SECUCODE="600001.SH", REPORTDATE="2020-09-30",
        NOTICE_DATE="2020-10-29", UPDATE_DATE="2021-10-27", EITIME="2020-10-28 18:14:00",
        BASIC_EPS=1., BPS=8., PARENT_NETPROFIT=125., WEIGHTAVG_ROE=14., MGJYXJJE=2.)])


def test_latest_timestamp_and_missing_financial_not_imputed():
    table = _table()
    table.loc[0,"BPS"] = None
    extra = pd.DataFrame([dict(SECUCODE="000005.SZ", REPORT_DATE="2020-09-30",
        NOTICE_DATE="2020-10-29", UPDATE_DATE="2020-10-28",
        EPSJB=-1., BPS=8., PARENTNETPROFIT=-125., ROEJQ=-14., MGJYXJJE=2.)])
    result = quarter.normalize([table, extra],"2020-09-30")
    assert result.available_date.tolist()==list(pd.to_datetime(["2021-10-27", "2020-10-29"]))
    assert result.source.tolist()==["CPD", "F10"]
    assert pd.isna(result.bps.iloc[0]) and result.profit.iloc[1]==-125
    table.loc[0,"EITIME"]="2022-01-05 01:00:00"
    assert quarter.normalize([table],"2020-09-30").available_date.iloc[0]==pd.Timestamp("2022-01-05")


@pytest.mark.parametrize("field,value",[("NOTICE_DATE","2020-09-30"),
    ("UPDATE_DATE",None), ("REPORTDATE","2020-06-30"), ("BASIC_EPS",float("inf"))])
def test_inconsistent_statement_stops_join(field,value):
    with pytest.raises(ValueError):
        quarter.normalize([_table().assign(**{field:value})],"2020-09-30")


def test_reject_duplicate_period():
    with pytest.raises(ValueError, match="duplicate"):
        quarter.normalize([pd.concat([_table(),_table()])],"2020-09-30")


def test_changed_snapshot_is_rejected(tmp_path):
    directory = tmp_path/"quarter"
    directory.mkdir()
    path = directory/"quarter.parquet"
    _table().to_parquet(path,index=False)
    root = tmp_path/"daily"
    root.mkdir()
    (root/"stock_basic.parquet").write_bytes(b"listing")
    meta = dict(files=quarter._fingerprint(directory),sha256=sha256(path.read_bytes()).hexdigest())
    (directory/"manifest.json").write_text(json.dumps(meta),encoding="utf8")
    pd.testing.assert_frame_equal(quarter.load_quarter(directory),_table())
    (root/"stock_basic.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError,match="fingerprint"):
        quarter.load_quarter(directory)

