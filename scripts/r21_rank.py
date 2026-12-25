"""Compare fixed exclusion counts while retaining R20 portfolio construction."""
from numbers import Integral

from scripts import r20_plans


def prepare(x, base, raw):
    original, _ = r20_plans.prepare(x, base, raw)
    ranks = raw.groupby([x.date, x.sector]).rank(method="average", pct=True)
    ranked = x[["date","sector","code"]].assign(gap=ranks.gap, both=ranks.max(axis=1))
    result = {}
    for day,g in ranked.groupby("date"):
        risks = {}
        for sector,grp in g.groupby("sector"):
            risks[sector] = {
                k: grp.dropna(subset=[k]).sort_values([k,"code"],ascending=[False,True]).code.tolist()
                for k in ("gap","both")
            }
        result[day] = original[day][0], risks
    return result


def plan(prepared, model, held, budgets):
    if model not in ("gap","both"):
        raise ValueError("unknown risk model")
    blocked, inputs = {}, {}
    for day,(sectors,risks) in prepared.items():
        excluded = set()
        owned = held.get(day, ())
        for sector,risk in risks.items():
            n = budgets.get((day,sector))
            if not isinstance(n, Integral) or isinstance(n,bool) or n<0:
                raise ValueError("invalid exclusion budget")
            eligible = [c for c in risk[model] if c not in owned]
            if len(eligible)<n:
                raise ValueError(f"insufficient candidates {day} {sector} {model}")
            excluded.update(eligible[:n])
        blocked[day] = excluded
        inputs[day] = sectors, {model:excluded}
    return r20_plans.plan(inputs,model,{}), blocked
