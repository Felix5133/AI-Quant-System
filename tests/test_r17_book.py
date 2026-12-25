import pandas as pd
import pytest

from scripts.r17_book import refresh


def test_latest_visible_period_beats_later_correction_and_excludes_same_day():
    x = pd.DataFrame(dict(code=["A"],date=pd.Timestamp("2024-05-01"),
        new_report_date=pd.Timestamp("2023-06-30"),new_book=10.,
        new_report_date_known=pd.Timestamp("2024-04-01")))
    rows = pd.DataFrame(dict(code="A",book=[20.,15.,99.],
        report_date=pd.to_datetime(["2023-12-31","2023-09-30","2024-03-31"]),
        available_date=pd.to_datetime(["2024-04-02","2024-04-29","2024-05-01"])))
    assert refresh(x,rows).selected.item()==20
    rows.loc[0,"book"]=float("nan")
    assert refresh(x,rows).selected.item()==10
    with pytest.raises(ValueError):
        refresh(x.assign(new_report_date_known=x.date),rows)
