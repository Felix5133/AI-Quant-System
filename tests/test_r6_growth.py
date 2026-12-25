import pandas as pd
import pytest

from scripts import r6_growth


def statements():
    # Prior trailing earnings = 11 + 20 - 7 = 24, current = 17 + 30 - 11 = 36.
    return pd.DataFrame(dict(code="600001", book=120., cash=1., profit=[7,20,11,30,17],
        report_date=pd.to_datetime(["2022-06-30","2022-12-31","2023-06-30","2023-12-31","2024-06-30"]),
        available_date=pd.to_datetime(["2022-08-05","2023-04-02","2023-08-18","2024-03-01","2024-08-17"])))


def sample():
    return pd.DataFrame(dict(code="600001", new_book=120., new_profit=36.,
        new_report_date=pd.Timestamp("2024-06-30"),
        date=pd.to_datetime(["2024-08-19","2024-08-18","2024-08-17"])),index=[5,2,5])


@pytest.mark.parametrize("component",range(5))
def test_waits_for_all_revisions_and_preserves_row_index(monkeypatch,component):
    raw=statements()
    raw.loc[component,"available_date"]=pd.Timestamp("2024-08-18")
    monkeypatch.setattr(r6_growth,"load_filings",lambda:raw)
    x=sample()
    actual=r6_growth.growth(x)
    assert actual.index.equals(x.index)
    assert actual.iloc[0]==pytest.approx(.1)
    assert actual.iloc[1:].isna().all()


def test_missing_previous_fiscal_quarter_does_not_substitute_annual(monkeypatch):
    monkeypatch.setattr(r6_growth,"load_filings",lambda:statements().iloc[1:])
    assert r6_growth.growth(sample()).isna().all()


@pytest.mark.parametrize("col",["new_profit","new_book"])
def test_rejects_inconsistent_source(monkeypatch,col):
    monkeypatch.setattr(r6_growth,"load_filings",statements)
    with pytest.raises(ValueError,match="inconsistent"):
        r6_growth.growth(sample().assign(**{col:10.}))


def test_negative_prior_earnings_and_nonpositive_equity(monkeypatch):
    raw=statements()
    raw.loc[1,"profit"]=-20.
    monkeypatch.setattr(r6_growth,"load_filings",lambda:raw)
    x=sample().assign(new_report_date=pd.Timestamp("2023-12-31"),new_profit=30.)
    assert r6_growth.growth(x).iloc[0]==pytest.approx(50/120)
    raw.loc[3,"book"]=0.
    assert r6_growth.growth(x.assign(new_book=0.)).isna().all()
