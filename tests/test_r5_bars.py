"""Constructed public quote samples. Never contact the provider in tests."""
import pandas as pd
import pytest

from scripts import r5_bars as bars


def session():
    am = pd.date_range("2026-01-05 09:35",periods=24,freq="5min")
    pm = pd.date_range("2026-01-05 13:05",periods=24,freq="5min")
    return pd.DataFrame(dict(date="2026-01-05",time=am.append(pm).strftime("%Y%m%d%H%M%S000"),
        code="sz.000012",open="10",high="12",low="9",close="11",volume="100",
        amount="1100",adjustflag="3"))


def test_first_seven_intervals_and_archive_identity(tmp_path,monkeypatch):
    monkeypatch.setattr(bars,"ROOT",tmp_path)
    monkeypatch.setattr(bars,"requests",lambda: [("2026-01-05","000012")])
    path = tmp_path/"2026-01-05-000012.csv"
    session().to_csv(path,index=False)
    x = bars.load_bars(seal=True)
    assert x.code.eq("000012").all()
    assert x.time.tolist()==pd.date_range("2026-01-05 09:35",periods=7,freq="5min").tolist()
    session().assign(close="10").to_csv(path,index=False)
    with pytest.raises(ValueError,match="altered"):
        bars.load_bars()
    session().assign(code="sh.600000").to_csv(path,index=False)
    with pytest.raises(ValueError,match="misfiled"):
        bars.load_bars()


@pytest.mark.parametrize("field,value",[
    ("adjustflag","2"), ("time","20260105094000000"), ("volume","-1"), ("high","8"),
    ("amount","inf"), ("open","nan"), ("time","20260106093500000")])
def test_bad_bar_fails(field,value):
    data = session()
    data.loc[0,field] = value
    with pytest.raises(ValueError):
        bars.normalize(data)
