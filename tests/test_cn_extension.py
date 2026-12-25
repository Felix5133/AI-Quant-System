"""Synthetic coverage, as-of and archive checks. No external data required."""
import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from scripts import cn_extension as ext


def inputs():
    sessions = pd.to_datetime(["2026-01-05","2026-01-06","2026-01-07"])
    listing = pd.DataFrame(dict(ipo_date=pd.to_datetime(["2010-02-03","2026-01-06"]),
                                out_date=pd.to_datetime(["2026-01-07",None])),
                           index=["000003","688500"])
    prices = pd.DataFrame(dict(code=["000003"]*3+["688500"]*2,
        date=pd.to_datetime(["2025-12-31","2026-01-05","2026-01-06",
                             "2026-01-06","2026-01-07"]),
        open=[10.,5.,5.,55.,56.],close=[10.,5.,5.,56.,57.],amount=[50.,60.,0.,91.,52.],
        is_st=[False,True,True,False,False],suspended=[False,False,True,False,False]))
    actions = pd.DataFrame(dict(date=pd.to_datetime(["2010-02-03","2026-01-05","2026-01-07"]),
                                code=["000003","000003","688500"],factor=[1.,2.,1.5]))
    return prices,listing,actions,sessions


def test_ex_date_uses_prior_close_and_expired_issuer_retained():
    x = ext._align(*inputs())
    assert x.code.tolist()==["000003","000003","688500","688500"]
    assert x.pre_close.iloc[0]==5. and x.suspended.iloc[1]
    assert x.is_st.tolist()==[True,True,False,False]
    assert x.factor.tolist()==[2.,2.,1.,1.5]
    assert pd.isna(x.pre_close.iloc[2]) and x.pre_close.iloc[3]==56./1.5


def test_missing_issuer_or_duplicate_quote_stops():
    p,l,a,s = inputs()
    with pytest.raises(ValueError,match="missing active"):
        ext._align(p.drop(index=2),l,a,s)
    with pytest.raises(ValueError,match="invalid quote"):
        ext._align(pd.concat([p,p.iloc[:1]]),l,a,s)
    with pytest.raises(ValueError,match="unusable"):
        ext._align(p,l,a.iloc[:2],s)
    p.loc[1,"close"]=np.nan
    with pytest.raises(ValueError,match="unusable"):
        ext._align(p,l,a,s)


def test_delayed_or_early_announcement_uses_later_date(monkeypatch):
    sample = pd.DataFrame(dict(SECUCODE=["000003.SZ"]*3,
        NOTICE_DATE=["2026-01-05","2026-03-01","2026-10-01"],
        END_DATE=["2026-01-15","2026-02-15","2026-09-01"],
        TOTAL_SHARES=[50,60,70],TOTAL_A_SHARES=[30,40,50],IS_USE=[0,0,0]))
    monkeypatch.setattr(ext.cn_financial,"read_year",lambda *args,**kw:sample)
    result = ext._shares()
    assert result.shares.tolist()==[50,60]
    assert result.available_date.tolist()==[pd.Timestamp("2026-01-15"),pd.Timestamp("2026-03-01")]


def test_archive_tamper_detected(monkeypatch,tmp_path):
    monkeypatch.setattr(ext,"ROOT",tmp_path)
    out = tmp_path/"2026.parquet"
    out.write_bytes(b"first")
    metadata = dict(start=ext.START,end=ext.END,base=ext.cn_daily.CHECKS,flags=ext.cn_daily.ST_HASH,
                    files={out.name:sha256(out.read_bytes()).hexdigest()})
    (tmp_path/"manifest.json").write_text(json.dumps(metadata))
    ext._verify()
    out.write_bytes(b"changed")
    with pytest.raises(ValueError,match="fingerprint"):
        ext.load_extra()
