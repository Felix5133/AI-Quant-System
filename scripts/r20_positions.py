"""Reconstruct actual month-end holdings from fills, independently of targets."""
import numpy as np


def held(panel, ledger, orders):
    """Return positive inventory by last session, after validating every close."""
    if not panel.index.is_monotonic_increasing:
        panel = panel.sort_index()
    idx = panel.index
    sessions = ledger.index
    if (not sessions.is_unique or not sessions.is_monotonic_increasing
            or not idx.unique("date").equals(sessions)):
        raise ValueError("misaligned sessions")
    if (not orders.date.isin(sessions).all() or orders.duplicated(["date","code"]).any()
            or not orders.side.isin(["buy","sell"]).all()
            or not np.isfinite(orders.quantity.to_numpy(dtype=float)).all()
            or not orders.quantity.ge(0).all() or not orders.quantity.mod(1).eq(0).all()):
        raise ValueError("invalid orders")
    trades = orders.loc[orders.quantity.gt(0)].copy()
    trades["delta"] = trades.quantity.where(trades.side=="buy",-trades.quantity)
    by_day = {d:dict(zip(g.code,g.delta)) for d,g in trades.groupby("date")}
    prices, ratios = panel.close.to_numpy(), panel.factor.to_numpy()
    active, gone = panel.tradable.to_numpy(), panel.delisted.to_numpy()
    ids = {c:i for i,c in enumerate(idx.levels[1])}
    starts = np.searchsorted(idx.codes[0],idx.levels[0].get_indexer(sessions))
    lookup = np.empty(len(ids),dtype=int)
    ends = set(sessions[~sessions.to_period("M").duplicated(keep="last")])
    qty, mark, factor, missing = {}, {}, {}, {}
    output, sums, counts = {}, [], []
    for d,a,b in zip(sessions,starts,[*starts[1:],len(panel)]):
        lookup.fill(-1)
        lookup[idx.codes[1][a:b]] = np.arange(a,b)
        changes = by_day.get(d,{})
        for c in sorted(set(qty)|set(changes)):
            i = lookup[ids[c]]
            if i<0 or not active[i] or gone[i]:
                if c in changes:
                    raise ValueError("halted fill")
                missing[c] = missing.get(c,0)+1
                if missing[c]>60 or (i>=0 and gone[i]):
                    qty.pop(c,None)
                continue
            missing[c] = 0
            n = qty.get(c,0)
            if n:
                n = int(np.floor(n*(ratios[i]/factor[c])+1e-9))
            n += changes.get(c,0)
            if n<0:
                raise ValueError("short inventory")
            mark[c],factor[c] = prices[i],ratios[i]
            if n:
                qty[c] = n
            else:
                qty.pop(c,None)
        counts.append(len(qty))
        sums.append(sum(n*mark[c] for c,n in qty.items()))
        if d in ends:
            output[d] = set(qty)
    np.testing.assert_array_equal(counts,ledger.positions)
    np.testing.assert_allclose(sums,ledger.equity-ledger.cash,rtol=0,atol=1e-6,equal_nan=False)
    return output
