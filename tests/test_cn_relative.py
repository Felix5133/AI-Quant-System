import numpy as np
import pandas as pd
import pytest

from scripts.cn_execution import replay
from scripts.cn_selection import attach
from scripts.cn_relative import BANDS, FIELDS, panel_scores, seats, targets, trailing
from scripts.cn_window import holdings


def test_quarter_cumulative_to_trailing_including_late_comparative_report():
    raw = pd.DataFrame(dict(code="000001",report_date=pd.to_datetime(
        ["2019-06-30","2019-12-31","2020-06-30"]), available_date=pd.to_datetime(
        ["2021-11-01","2020-04-01","2020-08-10"]), profit=[7,13,12],
        ocfps=[1.,2.,1.5], report_shares=[8,8,10],bps=4.))
    result = trailing(raw)
    assert len(result)==2
    assert result.q_profit.tolist()==[13,18] and result.q_cash.tolist()==[16,23]
    assert result.q_book.tolist()==[32,40]
    x = pd.DataFrame(dict(code="000001",date=pd.to_datetime(["2021-11-01","2021-11-02"])))
    assert attach(x,result,"period_end",FIELDS).q_profit.tolist()==[13,18]
    with pytest.raises(ValueError):
        trailing(pd.concat([raw,raw]))


def test_snapshot_removal_no_stale_membership_no_future_data():
    day = pd.Timestamp("2022-04-29")
    x = pd.DataFrame(dict(code=["000001","000002","000003"],date=[day]*3,band=BANDS[1],
        vol=.02,adv=1e8,impact=.1,profit=5.,roe=3.,ocfps=1.,eps=.5,bps=3.,mv=3e10))
    filings = pd.DataFrame(dict(code=x.code,period_end=pd.to_datetime(["2020-12-31"]*3),
        available_date=pd.to_datetime(["2022-04-01","2022-04-01","2022-04-29"]),
        q_profit=5.,q_book=10.,q_cash=7.))
    ind = pd.DataFrame(dict(code=["000001","000001","000002","000003"],
        available_date=pd.to_datetime(["2021-12-31","2022-04-29","2022-03-01","2022-03-01"]),
        industry=["A","D","B","C"]))
    data, common = panel_scores(x,filings,ind)
    assert list(common.code)==["000002"]
    assert not data.loc[data.code.eq("000001"),"has_sector"].item()
    assert not data.loc[data.code.eq("000003"),"has_quarter"].item()


def test_neutrality_small_sectors_and_single_name_limit():
    dates = pd.date_range("2022-01-31",periods=1)
    x = pd.DataFrame(dict(code=[str(i) for i in range(100)],date=dates[0],
        quarter_neutral=np.arange(100),industry=["a"]*92+list("bcdefghi")))
    w = targets(x,BANDS[0],"buffer",dates)[dates[0]]
    assert len(w)==30 and max(w.values())<=.05
    weight = x.code.map(w).groupby(x.industry).sum()
    np.testing.assert_allclose(weight, x.industry.value_counts(normalize=True).sort_index())
    assert sum(seats(pd.Series([1]*31)))==31
    with pytest.raises(ValueError):
        seats(pd.Series([29]))


def test_independent_position_reconciliation_with_split_and_sale():
    d = pd.bdate_range("2024-01-29",periods=6,name="date")
    index = pd.MultiIndex.from_product([d,["600001"]],names=["date","code"])
    frame = pd.DataFrame(dict(open=[10.,10.,5.,5.,5.,5.],close=[10.,10.,5.,5.,5.,5.],
        factor=[1.,1.,2.,2.,2.,2.],amount=1e9,tradable=True,delisted=False),index=index)
    ledger,orders = replay(frame,{d[0]:{"600001":.5},d[3]:{}})
    assert holdings(frame,ledger,orders)[d[3]]=={"600001":500000.}
    bad = orders.copy()
    bad.loc[0,"quantity"]+=100
    with pytest.raises(AssertionError):
        holdings(frame,ledger,bad)


def test_summary_distinguishes_first_close_from_target_and_no_short_annualization(tmp_path,monkeypatch):
    from scripts import cn_round2
    monkeypatch.setattr(cn_round2,"PHASES",{"new":("2026","2026")})
    key = "100-200/buffer"
    dates = pd.to_datetime(["2025-12-31","2026-01-30","2026-02-27"])
    ledger = pd.DataFrame(dict(equity=[100.,110.,99.], returns=[0.,.1,-.1],
        cash=0., positions=1, turnover=1., costs=0.,writeoff=0.),index=dates)
    orders = pd.DataFrame(dict(date=[dates[1]],quantity=1))
    benchmark = pd.DataFrame({"100-200":[.01,-.01],"market":[.1,-.1]},index=dates[1:])
    audit = pd.DataFrame(dict(strategy=key,first=dates[1],stage=["target","first_close"],
                               distance=[0.,.07]))
    cn_round2.summarize(tmp_path,{key:ledger},{key:orders},benchmark,audit)
    row = pd.read_csv(tmp_path/"summary.csv").iloc[0]
    assert row.target_gap==0 and row.filled_gap==.07
    assert np.isnan(row.annual) and row.net==pytest.approx(-.01)


def test_exposure_has_stable_accumulation_order():
    from scripts.cn_window import exposures
    day, first = pd.date_range("2026-01-05",periods=2)
    codes = [str(i) for i in range(100)]
    pool = pd.DataFrame(dict(date=day,code=codes,industry=["a"]*70+["b"]*30))
    w = {k:1/(i+1) for i,k in enumerate(codes)}
    def report(seq):
        return exposures("band/rule",pool,pool,{day:seq},{first:seq},
                         pd.DataFrame(index=[day,first]))
    assert report(w)==report(dict(reversed(list(w.items()))))
