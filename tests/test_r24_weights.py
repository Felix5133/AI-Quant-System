import numpy as np
import pandas as pd
import pytest

from scripts.cn_book_price import add_book_price
from scripts.r7_prune import ORIGINAL, score
from scripts.r24_weights import scores


def sample():
    return pd.DataFrame(dict(
        date=pd.to_datetime(["2022-01-31"]*3 + ["2022-02-28"]),
        new_report_date_known=pd.Timestamp("2022-01-30"),
        band="200-500", sector=list("AABA"), new_book=[1., 2., 3., 4.],
        mv=10., new_profit=[2., 1., 1., 1.], new_cash=[3., 1., 1., 1.],
        vol=1., adv=1., impact=1.
    ), index=[7, 2, 8, 9])


def test_fixed_weights_and_r23_reproduction():
    x = sample()
    result = scores(x)
    assert result.index.equals(x.index)
    assert list(result) == ["v40", "v30", "v25", "v20", "ep15", "bp15"]
    expected = add_book_price(x, score(x, ORIGINAL["200-500"]))
    pd.testing.assert_series_equal(result.v40, expected.rename("v40"), check_exact=True)
    # Stock 7 has ranks 1, .75, .75, 1, .5. Stocks 8 and 9 have no peers.
    np.testing.assert_allclose(result.loc[7], [.8, 2.5*.7/3+.225, .8125,
                                                2.5*.8/3+.15, .825, .8])
    np.testing.assert_allclose(result.loc[[8,9]], 1.)
    np.testing.assert_allclose(result.loc[[7,2]].mean(), .75)


def test_no_future_restatement_or_new_peer_effect():
    x = sample()
    prior = scores(x.iloc[:3])
    x.loc[9, "new_profit"] = -100.
    pd.testing.assert_frame_equal(scores(x).iloc[:3], prior, check_exact=True)
    x.loc[7, "new_report_date_known"] = x.loc[7, "date"]
    with pytest.raises(ValueError, match="available"):
        scores(x)
