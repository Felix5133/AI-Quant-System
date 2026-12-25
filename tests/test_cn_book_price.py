import numpy as np
import pandas as pd
import pytest

from scripts.cn_book_price import add_book_price
from scripts.r16_add import FACTORS, scores


def sample():
    return pd.DataFrame(dict(
        date=pd.to_datetime(["2022-01-31"] * 4 + ["2022-02-28"]),
        new_report_date_known=pd.Timestamp("2022-01-30"),
        band="200-500", sector=list("AAABA"), new_book=[2., 1., 2., 1., 1.],
        mv=[4., 2., 8., 4., 4.], new_profit=1., new_cash=1., vol=1., adv=2., impact=1.
    ), index=[7, 2, 4, 8, 9])


def test_same_as_r16_with_ties_and_separate_sector_and_date():
    x = sample()
    raw = pd.DataFrame({k: x.new_book / x.mv for k in FACTORS})
    frozen = scores(x, "200-500", raw)
    result = add_book_price(x, frozen.base)
    pd.testing.assert_series_equal(result, frozen.book_price, check_exact=True)
    np.testing.assert_allclose(5 * result - 4 * frozen.base, [5/6, 5/6, 1/3, 1., 1.])


@pytest.mark.parametrize("field,value", [
    ("new_report_date_known", pd.Timestamp("2022-01-31")),
    ("new_report_date_known", pd.Timestamp("2022-02-01")),
    ("new_report_date_known", pd.NaT), ("band", "100-200"),
    ("new_book", 0.), ("new_book", -1.), ("new_book", np.nan),
    ("mv", 0.), ("mv", np.inf), ("sector", None),
])
def test_reject_invalid_factor_input(field, value):
    x = sample()
    x.loc[7, field] = value
    with pytest.raises(ValueError):
        add_book_price(x, pd.Series(.5, index=x.index))


def test_reject_reordered_or_invalid_scores():
    x = sample()
    base = pd.Series(.5, index=x.index)
    with pytest.raises(ValueError):
        add_book_price(x, base.iloc[::-1])
    base.loc[4] = np.nan
    with pytest.raises(ValueError):
        add_book_price(x, base)
