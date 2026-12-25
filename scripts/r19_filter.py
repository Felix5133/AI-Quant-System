"""R19 industry risk exclusions before retention, with frozen sector budgets."""
import numpy as np

from scripts.cn_relative import seats


def plans(x, base, raw):
    if (not x.index.is_unique or not x.index.equals(base.index)
            or not x.index.equals(raw.index) or not raw.columns.is_unique
            or "base" in raw or not np.isfinite(base).all()
            or np.isinf(raw).any().any() or x.duplicated(["date", "code"]).any()
            or x[["date", "sector", "code"]].isna().any().any()):
        raise ValueError("invalid risk inputs")
    result = {key: {} for key in ["base", *raw.columns]}
    previous = {key: set() for key in result}
    for day, g in x[["date", "code", "sector"]].assign(base=base).groupby("date"):
        quota = seats(g.groupby("sector").size())
        # Rank ties in code order, independent of prior score and input order.
        risk = raw.loc[g.sort_values("code").index]
        groups = risk.groupby(g.sector)
        ranks = groups.rank(method="first", ascending=False)
        count = groups.transform("count") // 5
        room = g.groupby("sector").code.transform("size") - g.sector.map(quota)
        excluded = ranks.le(count.clip(upper=room, axis=0))
        ordered = g.sort_values(["base", "code"], ascending=[False, True])
        for key in result:
            weights = {}
            for sector, grp in ordered.groupby("sector"):
                n = quota[sector]
                names = grp.code if key == "base" else grp.code[~excluded.loc[grp.index, key]]
                names = names.tolist()
                keep = [c for c in names[:2*n] if c in previous[key]]
                picks = (keep + [c for c in names if c not in keep])[:n]
                weights.update(dict.fromkeys(picks, len(grp)/len(g)/n))
            if max(weights.values()) > .050000001 or abs(sum(weights.values())-1) > 1e-10:
                raise ValueError("invalid weights")
            result[key][day] = weights
            previous[key] = set(weights)
    return result
