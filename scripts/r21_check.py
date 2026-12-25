"""Independent audit of matched new-entry exclusion counts and allocations."""
import numpy as np
import pandas as pd

from scripts.cn_relative import seats


def check(x, raw, actual, budgets, model, targets, blocked):
    days = set(x.date)
    if (model not in ("gap", "both") or not x.index.equals(raw.index)
            or x.duplicated(["date", "code"]).any() or not x.index.is_unique
            or set(targets) != days or set(blocked) != days or not days <= actual.keys()):
        raise ValueError("incomplete audit inputs")
    groups = ["date", "sector"]
    z = x[groups + ["code"]].join(raw[["gap", "downside"]])
    counts = z.groupby(groups, observed=True).size()
    if set(counts.index) != set(budgets):
        raise ValueError("missing sector budgets")
    expected = pd.Series(budgets).reindex(counts.index)
    rank = z.groupby(groups, observed=True)[["gap", "downside"]].rank(pct=True)
    z["risk"] = rank.gap if model == "gap" else rank.max(axis=1)
    keys = list(zip(z.date, z.code))
    z["held"] = [c in actual[d] for d,c in keys]
    z["excluded"] = [c in blocked[d] for d,c in keys]
    z["selected"] = [c in targets[d] for d,c in keys]
    if (z.excluded.sum() != sum(map(len, blocked.values()))
            or z.selected.sum() != sum(map(len, targets.values()))
            or (z.excluded & (z.held | z.selected)).any()):
        raise ValueError("unknown, held or selected exclusions")
    np.testing.assert_array_equal(z.groupby(groups, observed=True).excluded.sum(), expected)
    eligible = z.loc[~z.held & z.risk.notna()].sort_values(["risk","code"], ascending=[False,True])
    order = eligible.groupby(groups, observed=True).cumcount()
    limit = expected.reindex(pd.MultiIndex.from_frame(eligible[groups])).to_numpy()
    if set(eligible.index[order < limit]) != set(z.index[z.excluded]):
        raise ValueError("wrong risk exclusions")
    quota = pd.concat({d:seats(v.droplevel(0)) for d,v in counts.groupby(level=0)}, names=groups)
    np.testing.assert_array_equal(z.groupby(groups, observed=True).selected.sum(), quota)
    weights = counts / counts.groupby(level=0).transform("sum") / quota
    picks = z[z.selected]
    np.testing.assert_allclose([targets[d][c] for d,c in zip(picks.date,picks.code)],
                               weights.reindex(pd.MultiIndex.from_frame(picks[groups])),
                               atol=1e-12, rtol=0, equal_nan=False)
