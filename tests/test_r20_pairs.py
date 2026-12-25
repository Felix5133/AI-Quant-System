import numpy as np
import pandas as pd
import pytest

from scripts.r20_pairs import compare


def books():
    d = pd.bdate_range("2025-12-03", periods=21).append(pd.DatetimeIndex(["2026-01-05"]))
    x = pd.DataFrame(dict(returns=[-.05, -.03]+[.01]*19+[-.95], equity=1e6,
                          costs=0., turnover=0., drawdown=-.1), index=d)
    result = {f"200-500/{k}/{cost}": x for cost in (1, 2)
              for k in "base gap downside both entry_gap entry_downside entry_both".split()}
    y = x.assign(returns=x.returns+.01, costs=2., turnover=.1, drawdown=-.09, equity=1e6*1.02**6)
    y.iloc[-1] = np.nan
    result["200-500/entry_both/2"] = y
    return result


def test_cost_matched_joint_and_entry_deltas():
    pairs = compare(books()).set_index(["cost","left","right"])
    assert len(pairs)==26 and pairs.index.is_unique
    for right in ("base","entry_gap","entry_downside","both"):
        np.testing.assert_allclose(pairs.loc[(2,"entry_both",right)],
                                   [.01,.01,.01,.02,.35,42.,.01])
    np.testing.assert_allclose(pairs.loc[1], 0.)


def test_reject_missing_path_or_different_calendar():
    x = books()
    x["200-500/gap/1"] = x["200-500/gap/1"].iloc[1:]
    with pytest.raises(ValueError, match="misaligned"):
        compare(x)
    x.pop("200-500/gap/1")
    with pytest.raises(ValueError, match="family"):
        compare(x)
