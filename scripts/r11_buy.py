"""One offline buy-side buffer trial using frozen replay on successive prefixes."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quant.workflow import checked, attempt
from quant.research import digest, save
from scripts.r7_light import verify
from scripts.r7_prune import MARKET, ORIGINAL, historical, holdings, replay
from scripts.cn_execution import _round_lot


def adjust(code, shares, price, equity, weight):
    if not np.isfinite([shares, price, equity, weight]).all() or min(price, equity) <= 0:
        raise ValueError("invalid signal")
    delta = _round_lot(code, equity*weight/price)-shares
    if shares > 0 and 0 < delta*price < 5000 and _round_lot(code, shares) == shares:
        # Half a share inside the rounding interval avoids binary underflow.
        retained = (shares+.5)*price/equity
        if retained >= weight or _round_lot(code, equity*retained/price) != shares:
            raise ValueError("lot mismatch")
        return retained
    return weight


def advance(state, days, quotes, orders, ledger):
    trades = orders[orders.quantity.gt(0) & orders.date.isin(days)]
    fills = {}
    for r in trades.itertuples():
        fills.setdefault(r.date, {})[r.code] = r.quantity if r.side == "buy" else -r.quantity
    for day in days:
        changes = fills.get(day, {})
        for code in sorted(state.keys() | changes.keys()):
            n, ratio, price, stale = state.get(code, (0, 1., 0., 0))
            row = quotes.get((day, code))
            if row is None or not row.tradable or row.delisted:
                if code in changes:
                    raise ValueError("halted fill")
                if stale >= 60 or (row and row.delisted):
                    state.pop(code)
                else:
                    state[code] = n, ratio, price, stale+1
                continue
            n = int(np.floor(n*(row.factor/ratio)+1e-9))+changes.get(code, 0)
            if n < 0:
                raise ValueError("short")
            if n:
                state[code] = n, row.factor, row.close, 0
            else:
                state.pop(code, None)
        if abs(sum(n*p for n, _, p, _ in state.values())-
               (ledger.at[day, "equity"]-ledger.at[day, "cash"])) > 1e-5:
            raise ValueError("inventory mismatch")


def run(first, second, dest):
    band = "200-500"
    active = verify(first, second)[band]["active"]
    if tuple(active) != ORIGINAL[band]:
        raise ValueError("unexpected selection")
    model = band+"/"+ "+".join(active)
    files = [first/"complete.json", second/"complete.json", Path("scripts/r11_buy.py"),
             Path("docs/SPEC/CN_ROUND11.md"), Path("scripts/r7_light.py")]
    save(dest/"plan.json", dict(deploy=False, holdout=False, trials=1,
         inputs={str(p):digest(p) for p in files}))
    targets = pd.read_parquet(checked(first, "targets.parquet"))
    targets = targets[targets.model.eq(model) & (targets.date < "2025-12-01")]
    panel = pd.read_parquet(checked(MARKET, "market.parquet")).loc[:pd.Timestamp("2025-12-31")]
    panel = panel[panel.index.get_level_values("code").isin(targets.code.unique())]
    panel.index = panel.index.remove_unused_levels()
    ref = pd.read_parquet(checked(first, "daily.parquet"))
    ref = ref[ref.strategy.eq(model+"/1")].set_index("date").loc[:"2025"]
    original = {d:dict(zip(g.code, g.weight)) for d, g in targets.groupby("date")}
    base, old = replay(panel, original)
    pd.testing.assert_frame_equal(base, ref[base.columns], check_exact=True, check_freq=False)
    if len(original) != 72:
        raise ValueError("missing signals")
    plan, state, records = {}, {}, []
    previous = None
    for day, weights in original.items():
        revised = weights.copy()
        if previous is not None:
            ledger, orders = replay(panel.loc[:day], plan)
            days = ledger.index[ledger.index > previous]
            data = panel.loc[days[0]:day, ["tradable", "delisted", "factor", "close"]]
            quotes = {r.Index:r for r in data.itertuples()}
            advance(state, days, quotes, orders, ledger)
            equity = ledger.at[day, "equity"]
            for code in state.keys() & weights.keys():
                n, _, price, stale = state[code]
                if not stale:
                    revised[code] = adjust(code, n, price, equity, weights[code])
        records.extend((day, c, weights[c], w) for c,w in revised.items())
        plan[day] = revised
        previous = day
    result, new = replay(panel, plan)
    holdings(panel, result, new)
    table = pd.DataFrame(records, columns=["date","code","original","weight"])
    table.to_csv(dest/"targets.csv", index=False)
    result.to_parquet(dest/"daily.parquet")
    new.to_parquet(dest/"orders.parquet", index=False)
    diff = (result.returns-base.returns).loc["2020":]
    stats = dict(base=historical(base), trial=historical(result),
                 changes=int(table.original.ne(table.weight).sum()),
                 tracking=float(diff.std()*np.sqrt(len(diff)/6)),
                 fills=[int(o.quantity.gt(0).sum()) for o in (old,new)])
    print(stats)
    save(dest/"stats.json", stats)


if __name__ == "__main__":
    first, second = map(Path, sys.argv[1:])
    with attempt(first, "r11_buy") as dest:
        run(first, second, dest)
