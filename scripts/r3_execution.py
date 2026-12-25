"""Third round, offline-only pre-open sizing for Shanghai and Shenzhen equities.

Cash on hand at the prior close finances today's buys. Orders reserve worst-
case cash including fees. The participation rate limits notional relative to
the prior observed trading session, not actual opening-auction liquidity.
"""
from math import floor, isfinite

import numpy as np
import pandas as pd

from scripts.cn_execution import _Position, _band, _checked_dates, _fees, _round_lot


def _limits(cols, i, code, date, ref, st):
    if i is not None and "pre_close" in cols:
        pc = cols["pre_close"][i]
        if isfinite(pc) and pc > 0:
            ref = pc
    band = _band(code, date, st)
    bounds = []
    for key, mult in (("limit_down",1-band), ("limit_up",1+band)):
        value = cols[key][i] if i is not None and key in cols else np.nan
        if not isfinite(value) or value <= 0:
            value = max(.01, floor(ref * mult * 100 + .50000001) / 100)
        bounds.append(value)
    if bounds[0] > bounds[1]:
        raise ValueError("inconsistent exchange limits")
    return bounds


def _reserve(value, date, cost):
    return value+sum(_fees(value, False, date, cost))


def _allocate(instructions, budget, date, cost):
    """Freeze quantities before looking at ANY opening price or auction result."""
    needs = {code:_reserve(qty*high,date,cost)
             for buy,code,_,high,qty,_ in instructions if buy and qty}
    remaining = sum(needs.values())
    for buy,code,low,high,qty,status in sorted(instructions):
        if buy and qty:
            requested = needs[code]
            if remaining > budget:
                allowance = budget * (requested/remaining)
                qty = _round_lot(code, qty*allowance/requested)
                # Minimum commission can exceed the price of several shares.
                # Find the largest affordable quantity before rounding to lots.
                if qty and _reserve(qty*high,date,cost)>allowance:
                    affordable, excess = 0, qty
                    while excess - affordable > 1:
                        mid = (affordable + excess) // 2
                        if _reserve(mid*high,date,cost) <= allowance:
                            affordable = mid
                        else:
                            excess = mid
                    qty = _round_lot(code, affordable)
                if not qty:
                    status = "cash"
            remaining -= requested
            if qty:
                budget -= _reserve(qty*high,date,cost)
                if budget < -1e-6:
                    raise ValueError("cash reservation overrun")
        yield buy,code,low,high,qty,status


def replay(panel, targets, capital=1_000_000, cost=1, participation=.001):
    """Month-end targets, next-open attempts, no shorting or same-day sale credit.

    Uses the same signal and accounting conventions as cn_execution. Pending
    purchases are cancelled on an ST day. Halt and limit fills are rejected
    without reallocating their unused reserves at that same opening auction.
    """
    if (not isfinite(capital) or capital <= 0 or not isfinite(cost) or cost < 0
            or not 0 < participation <= 1):
        raise ValueError("invalid capital, friction or participation")
    dates = _checked_dates(panel, targets)
    if not panel.index.is_monotonic_increasing or not panel.index.levels[0].is_monotonic_increasing:
        panel = panel.sort_index()
    cols = {}
    for key in ("open", "close", "amount", "factor", "limit_up", "limit_down",
                "pre_close", "tradable", "st", "delisted"):
        if key in panel or key in ("open", "close", "amount", "factor"):
            values = panel[key].to_numpy()
            cols[key] = (values if values.dtype.kind in "biuf" else
                         panel[key].to_numpy(dtype=float,na_value=np.nan))
    idx = panel.index
    date_ids, name_ids = idx.codes
    starts = np.searchsorted(date_ids,idx.levels[0].get_indexer(dates))
    names = {c:i for i,c in enumerate(idx.levels[1])}
    rows = np.empty(len(names),dtype=np.intp)
    cash = peak = previous = float(capital)
    book, ledger, orders = {}, [], []
    signal = None
    for day, first, end in zip(dates, starts, [*starts[1:],len(panel)]):
        date = day.year*10000+day.month*100+day.day
        rows.fill(-1)
        rows[name_ids[first:end]] = np.arange(first,end)
        budget = cash
        traded = fees = loss = 0.
        observations, instructions = {}, []
        for code in sorted(book.keys() | targets.get(day,{}).keys()):
            j = int(rows[names[code]])
            gone = j >= 0 and "delisted" in cols and cols["delisted"][j] == 1
            i = j if j >= 0 and not gone and ("tradable" not in cols or cols["tradable"][j]==1) else None
            observations[code] = i,gone
            p = book.get(code)
            if p is None:
                continue
            if i is not None:
                factor = cols["factor"][i]
                if not isfinite(factor) or factor<=0:
                    raise ValueError(f"invalid adjustment {day} {code}")
                if factor != p.factor:
                    ratio = factor / p.factor
                    p.close /= ratio
                    p.factor = factor
                    target = round((p.shares+p.pending)*ratio)
                    exact = p.shares*ratio
                    p.shares = floor(exact+1e-9)
                    cash += max(0.,exact-p.shares)*p.close
                    p.pending = target-p.shares if p.pending else 0
            if not p.pending:
                continue
            st = j >= 0 and "st" in cols and cols["st"][j] != 0
            buy = p.pending > 0
            low, high = _limits(cols, i, code, date, p.close, st)
            status = ""
            cap = int(p.amount*participation/high)
            desired = min(abs(p.pending),cap)
            qty = desired if not buy and desired==p.shares else _round_lot(code,desired)
            if buy and st:
                status = "st"
                p.pending = qty = 0
            elif not qty:
                status = "capacity" if cap<abs(p.pending) else "lot"
                if status=="lot":
                    p.pending = 0
            instructions.append((buy,code,low,high,qty,status))

        frozen = list(_allocate(instructions,budget,date,cost))
        for buy,code,low,high,qty,status in frozen:
            p = book[code]
            i = observations[code][0]
            price = cols["open"][i] if i is not None else np.nan
            if not isfinite(price) or price<=0:
                qty,status = 0,"halt"
            elif abs(round(price*100)-price*100)>1e-6:
                qty,status = 0,"tick"
            elif qty and buy and price>=high-1e-7:
                qty,status = 0,"limit_up"
            elif qty and not buy and price<=low+1e-7:
                qty,status = 0,"limit_down"
            elif qty and (price<low-1e-7 or price>high+1e-7):
                qty,status = 0,"outside_band"
            value, breakdown = 0.,(0.,)*4
            if qty:
                value = qty*price
                breakdown = _fees(value,not buy,date,cost)
                charge = sum(breakdown)
                cash += (-value if buy else value)-charge
                if cash < -1e-6:
                    raise ValueError("negative cash")
                fees += charge
                traded += value
                p.shares += qty if buy else -qty
                p.pending -= qty if buy else -qty
                status = "partial" if p.pending else "filled"
            orders.append((day,signal,code,"buy" if buy else "sell",qty,price,
                           value,*breakdown,sum(breakdown),status))

        for code,(i,gone) in observations.items():
            p = book.get(code)
            close = cols["close"][i] if i is not None else np.nan
            if gone or not isfinite(close) or close<=0:
                if p is not None:
                    p.stale += 1
                    if gone or p.stale>60:
                        loss += p.shares*p.close
                        del book[code]
                continue
            amount,factor = cols["amount"][i],cols["factor"][i]
            if not isfinite(factor) or factor<=0:
                raise ValueError(f"invalid adjustment {day} {code}")
            if p is None:
                p = book[code] = _Position(close,factor,0.)
            p.close,p.stale = close,0
            p.amount = amount if isfinite(amount) and amount>0 else 0.
        equity = cash+sum(p.shares*p.close for p in book.values())
        peak = max(peak,equity)
        ledger.append((equity,equity/previous-1 if previous else 0.,equity/peak-1,
                       cash,sum(p.shares>0 for p in book.values()),
                       traded/previous if previous else 0.,fees,
                       sum(p.stale>0 and p.shares>0 for p in book.values()),loss))
        previous = equity
        if day in targets:
            signal = day
            for code,p in book.items():
                p.pending = _round_lot(code,equity*targets[day].get(code,0.)/p.close)-p.shares
        book = {c:p for c,p in book.items() if p.shares or p.pending}
    return (pd.DataFrame(ledger,index=dates,columns=[
                "equity","returns","drawdown","cash","positions","turnover","costs",
                "stale","writeoff"]),
            pd.DataFrame(orders,columns=[
                "date","signal_date","code","side","quantity","price","notional",
                "commission","transfer","stamp","impact","costs","status"]))
