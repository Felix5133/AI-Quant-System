"""R20 fixed industry quotas and position-aware entry exclusions."""
import numpy as np
import pandas as pd

from scripts.cn_relative import seats


def prepare(x, base, raw):
    if (not x.index.is_unique or not x.index.equals(base.index)
            or not x.index.equals(raw.index) or not raw.columns.is_unique
            or set(raw.columns) != {"gap", "downside"} or not np.isfinite(base).all()
            or np.isinf(raw).any().any() or x.duplicated(["date", "code"]).any()
            or x[["date", "sector", "code"]].isna().any().any()):
        raise ValueError("invalid risk inputs")
    prepared = {}
    flags = pd.DataFrame(False, index=x.index, columns=raw.columns)
    for day, g in x[["date", "code", "sector"]].assign(base=base).groupby("date"):
        quota = seats(g.groupby("sector").size())
        groups = raw.loc[g.sort_values("code").index].groupby(g.sector)
        ranks = groups.rank(method="first", ascending=False)
        room = g.groupby("sector").code.transform("size") - g.sector.map(quota)
        limit = (groups.transform("count") // 5).clip(upper=room, axis=0)
        flags.loc[g.index] = ranks.le(limit).loc[g.index]
        ordered = g.sort_values(["base", "code"], ascending=[False, True])
        blocked = {k: set(g.code[flags.loc[g.index, k]]) for k in raw}
        blocked["both"] = blocked["gap"] | blocked["downside"]
        blocked["base"] = set()
        sectors = []
        for sector, grp in ordered.groupby("sector"):
            n = quota[sector]
            sectors.append((grp.code.tolist(), n, len(grp)/len(g)/n))
        prepared[day] = sectors, blocked
    return prepared, flags


def plan(prepared, model, held):
    entry = model.startswith("entry_")
    factor = model.removeprefix("entry_")
    if model != "base" and factor not in ("gap", "downside", "both"):
        raise ValueError("unknown model")
    result, previous = {}, set()
    for day, (sectors, blocked) in prepared.items():
        excluded = blocked[factor]
        if entry:
            excluded = excluded.difference(held.get(day, ()))
        weights = {}
        for ordered, n, weight in sectors:
            names = [c for c in ordered if c not in excluded]
            if len(names) < n:
                raise ValueError(f"insufficient eligible names {day} {model}")
            keep = [c for c in names[:2*n] if c in previous]
            picks = (keep + [c for c in names if c not in keep])[:n]
            weights.update(dict.fromkeys(picks, weight))
        if max(weights.values()) > .050000001 or abs(sum(weights.values())-1) > 1e-10:
            raise ValueError("invalid weights")
        previous = set(weights)
        result[day] = weights
    return result
