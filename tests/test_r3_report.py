"""Synthetic accounting, timing and target drift boundary cases."""
import pandas as pd
import pytest

from quant.research import digest, save
from scripts.r3_check_sources import compare
from scripts.r3_report import closed_spells, industry_drift, recoveries
from scripts.r3_study import choose, exact, industry


def test_exposure_keeps_prior_signal_classification_even_after_new_publication():
    days = pd.to_datetime(["2023-01-31","2023-02-01","2023-02-02"])
    first = pd.Timestamp("2022-12-30")
    snapshots = pd.DataFrame(dict(code=["a","b","a","c"],industry=["A","B","B","A"],
                                  available_date=[first,first,days[1],days[1]]))
    sample = pd.DataFrame(dict(code=["a","b"],date=days[0],band="200-500",
                               sector=["A","B"],sector_known=first))
    marks = pd.DataFrame(dict(strategy="200-500/retain",code=["a","b","a","b","c"],
                               value=[50,50,30,50,20],date=[days[1]]*2+[days[2]]*3))
    gap = industry_drift(marks,sample,snapshots,days)
    assert gap.session.tolist()==[1,2]
    assert gap.gap.tolist()==pytest.approx([0,.2])
    rows = industry(pd.DataFrame(dict(date=days[1:],code="b")),snapshots,"sector")
    assert rows.sector.iloc[0]=="B" and pd.isna(rows.sector.iloc[1])


def test_holding_time_counts_sessions_and_omits_unfinished_positions():
    days = pd.bdate_range("2023-02-03",periods=6)
    marks = pd.DataFrame(dict(strategy="A",code="a",date=days[[0,1,3,5]]))
    assert closed_spells(marks,days).loc["A"]==1.5


def test_swap_credit_is_separate_and_uses_listing_open_after_fees():
    days = pd.to_datetime(["2023-03-16","2023-03-17","2023-04-19"])
    ledger = pd.DataFrame(dict(strategy=["200-500/double"],date=days[1],writeoff=1000.))
    marks = pd.DataFrame(dict(strategy=["200-500/double"],date=days[0],code="002013",value=1000.))
    panel = pd.DataFrame(dict(date=days,code=["002013","002013","600372"],
        close=[10,None,21],open=[9,None,20],delisted=[False,True,False],
        tradable=[True,False,True])).set_index(["date","code"])
    row = recoveries(ledger,marks,panel,days).iloc[0]
    assert row.replacement==66 and row.listing==days[-1]
    assert row.net_credit==pytest.approx(1320-10-1320*(.001+.001+.00001))
    assert ledger.writeoff.item()==1000
    with pytest.raises(ValueError,match="unverified"):
        recoveries(ledger,marks,panel.assign(delisted=False),days)


def test_quarter_requires_period_end():
    with pytest.raises(ValueError,match="invalid vintage"):
        exact(pd.DataFrame(dict(code=["a"],report_date=pd.Timestamp("2022-09-29"),
                                available_date=pd.Timestamp("2022-10-10"))),False)


def test_report_comparison_requires_distinct_parents_and_unchanged_tables(tmp_path):
    def create(folder,parent,content):
        folder.mkdir()
        save(folder/"request.json",dict(mode="cn_third_report",parent=parent,deploy=False))
        save(folder/"source.json",dict(inputs={}))
        (folder/"dashboard.html").write_text(parent)
        for name in ("mergers","metrics_2020_2025","industry_daily","round2_original","holding_83m","vintages"):
            (folder/(name+".csv")).write_text(content)
        save(folder/"complete.json",{p.name:digest(p) for p in folder.iterdir() if p.name!="request.json"})
        return folder
    first = create(tmp_path/"a","parent1","100")
    compare(first,create(tmp_path/"b","parent2","100"))
    with pytest.raises(ValueError,match="independent"):
        compare(first,first)
    with pytest.raises(ValueError,match="independent"):
        compare(first,create(tmp_path/"c","parent3","101"))


def test_later_prices_do_not_change_prior_ranks_or_industry_weights():
    dates = pd.to_datetime(["2022-09-30","2022-10-31"])
    pool = pd.DataFrame(dict(code=[f"{i:06}" for i in range(100)],date=dates[0],
        sector=["A"]*40+["B"]*60,vol=range(100),adv=1.,impact=.01,
        new_cash=3.,new_book=10.,new_profit=1.,mv=100.))
    for band in ("100-200","200-500"):
        plan = choose(pool,band,"retain")
        later = pool.assign(date=dates[1],vol=-pool.vol)
        both = choose(pd.concat([pool,later],ignore_index=True),band,"retain")
        assert both[dates[0]]==plan[dates[0]]
        assert both[dates[0]]!=both[dates[1]]
        for group in both.values():
            assert sum(w for c,w in group.items() if int(c)<40)==pytest.approx(.4)
            assert max(group.values())<=.05
