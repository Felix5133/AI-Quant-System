import pandas as pd
import pytest

from scripts.r21_rank import plan, prepare


def sample():
    x = pd.DataFrame(dict(code=list(range(60))*2,date=[1]*60+[2]*60))
    x["sector"] = x.code//30
    raw = pd.DataFrame(dict(gap=-x.code.astype(float),downside=x.code.astype(float)))
    raw.loc[x.code.eq(29),"gap"] = float("nan")
    return prepare(x,-x.code,raw), {(d,s):2 for d in (1,2) for s in (0,1)}


def test_fixed_counts_with_different_portfolios():
    data, budgets = sample()
    tg, gap = plan(data,"gap",{2:{0}},budgets)
    tb, both = plan(data,"both",{2:{29,59}},budgets)
    assert gap == {1:{0,1,30,31},2:{1,2,30,31}}
    assert both == {1:{0,29,30,59},2:{0,28,30,31}}
    for weights, blocked in [(tg,gap),(tb,both)]:
        for d,w in weights.items():
            assert len(w)==30 and not set(w)&blocked[d]
            assert sum(v for c,v in w.items() if c<30)==pytest.approx(.5)


def test_invalid_or_infeasible_budget():
    data,budgets = sample()
    with pytest.raises(ValueError, match="insufficient"):
        plan(data,"gap",{1:set(range(28))},budgets)
    with pytest.raises(ValueError, match="invalid"):
        plan(data,"both",{}, {})
