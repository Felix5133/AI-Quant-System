import numpy as np
import pandas as pd
import pytest

from scripts.r6_study import plans as baseline
from scripts.r19_filter import plans


def universe(n=50):
    x = pd.DataFrame({"date": [1]*n + [2]*n, "code": list(range(n))*2,
                      "sector": (["a"]*10 + ["b"]*(n-10))*2})
    base = -x.code
    risk = pd.DataFrame({"tied": 1., "partial": np.nan}, index=x.index)
    risk.loc[x.code.between(1, 9), "partial"] = 1.
    return x, base, risk


def test_quota_missing_data_ties_and_unfiltered_replay():
    x, base, risk = universe()
    result = plans(x, base, risk)
    assert result["base"] == baseline(x, base.to_frame("base"))["base"]
    for model, expected in [("tied", {2,3,4,5,6,7}), ("partial", {0,2,3,4,5,6})]:
        weights = result[model][1]
        assert set(weights) & set(range(10)) == expected
        assert sum(weights[i] for i in expected) == pytest.approx(.2)
        assert len(weights) == 30
    shuffled = x.sample(frac=1, random_state=18)
    assert plans(shuffled, base.loc[shuffled.index], risk.loc[shuffled.index]) == result


def test_incumbent_exclusion_precedes_retention():
    x, base, risk = universe()
    risk.loc[(x.date == 2) & (x.code == 2), "tied"] = 10.
    base.loc[(x.date == 2) & (x.code == 3)] = -100
    picks = plans(x, base, risk)["tied"]
    assert 2 in picks[1] and 2 not in picks[2]
    assert 3 in picks[2]


def test_protect_required_seats_and_reject_misalignment():
    x, base, risk = universe(30)
    result = plans(x, base, risk)
    assert result["tied"] == result["base"]
    with pytest.raises(ValueError):
        plans(x, base, risk.iloc[::-1])
