import numpy as np
import pandas as pd
import pytest

from scripts.r19_filter import plans
from scripts.r20_plans import prepare, plan


def universe(n=60):
    x = pd.DataFrame(dict(date=[1]*n+[2]*n, code=list(range(n))*2, sector="a"))
    risk = pd.DataFrame(dict(gap=-x.code.astype(float), downside=x.code.astype(float)))
    return x, -x.code, risk


def test_matches_prior_rule_and_union():
    x, base, risk = universe()
    x.loc[x.code.lt(10), "sector"] = "b"
    risk.loc[x.code.lt(10), "gap"] = 2
    risk.loc[x.code.lt(8), "downside"] = np.nan
    x = x.sample(frac=1, random_state=20)
    base, risk = base.loc[x.index], risk.loc[x.index]
    prepared, flags = prepare(x, base, risk)
    assert flags.index.equals(x.index)
    assert flags.gap[x.code.lt(10)].equals(x.code[x.code.lt(10)].lt(2))
    for key, expected in plans(x, base, risk).items():
        assert plan(prepared, key, {}) == expected
    selected = plan(prepared, "both", {})
    for d, weights in selected.items():
        assert not set(weights).intersection(x.code[x.date.eq(d) & flags.any(axis=1)])
        assert len(weights) == 30


def test_unfilled_target_is_not_a_position():
    x, base, risk = universe()
    risk.loc[x.date.eq(2) & x.code.isin([12,13]), "gap"] = 100
    prepared, _ = prepare(x, base, risk)
    normal = plan(prepared, "both", {})
    entry = plan(prepared, "entry_both", {2:{12}})
    assert entry[1] == normal[1] and {12,13} <= set(entry[1])
    assert not {12,13}.intersection(normal[2])
    assert 12 in entry[2] and 13 not in entry[2]
    assert plan(prepared, "entry_both", {}) == normal


def test_fail_closed_when_union_too_large():
    x, base, risk = universe(40)
    prepared, _ = prepare(x, base, risk)
    with pytest.raises(ValueError, match="insufficient"):
        plan(prepared, "both", {})
    with pytest.raises(ValueError, match="invalid"):
        prepare(x, base, risk.iloc[::-1])
