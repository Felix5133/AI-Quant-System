import numpy as np
import pandas as pd
import pytest

from scripts.r22_pairs import compare


def books():
    d = pd.bdate_range("2025-12-03", periods=21).append(pd.DatetimeIndex(["2026-01-05"]))
    x = pd.DataFrame(dict(returns=[-.05, -.03]+[.01]*19+[-.95], equity=1e6,
                          costs=0., turnover=np.arange(len(d), dtype=float), drawdown=-.1), index=d)
    result = {f"200-500/{k}/{cost}": x for cost in (1, 2)
              for k in "base1 base2 base3 gap1 gap2 gap3".split()}
    y = x.assign(returns=x.returns+.01, costs=2., turnover=x.turnover+.1, drawdown=-.09, equity=1e6*1.02**6)
    y.iloc[-1] = np.nan
    result["200-500/gap3/2"] = y
    return result


def test_paired_turnover_same_dates_and_cost():
    pairs = compare(books()).set_index(["cost","left","right"])
    expected = {("gap1","gap2"),("gap3","gap2"),("base1","base2"),("base3","base2"),
                ("gap1","base1"),("gap2","base2"),("gap3","base3")}
    assert len(pairs)==14 and pairs.index.is_unique
    assert set(pairs.loc[2].index)==expected
    for right in ("gap2","base3"):
        np.testing.assert_allclose(pairs.loc[(2,"gap3",right)],
                                   [.01,.01,.01,.02,.35,42.,.01,.35,.35])
    np.testing.assert_allclose(pairs.loc[1], 0.)


def test_variable_turnover_and_direction():
    x = books()
    path = x["200-500/base2/1"].copy()
    path.iloc[0, path.columns.get_loc("turnover")] += 6
    x["200-500/base2/1"] = path
    pairs = compare(x).set_index(["cost","left","right"])
    row = pairs.loc[(1,"base1","base2")]
    assert row.turnover_delta == -1
    assert row.turn_lo < row.turnover_delta < row.turn_hi
    assert row.turn_hi == 0


def test_reject_missing_path_or_different_calendar():
    x = books()
    x["200-500/gap1/1"] = x["200-500/gap1/1"].iloc[1:]
    with pytest.raises(ValueError, match="misaligned"):
        compare(x)
    x.pop("200-500/gap1/1")
    with pytest.raises(ValueError, match="family"):
        compare(x)
