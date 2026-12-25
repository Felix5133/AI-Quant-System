"""Offline Shanghai/Shenzhen equity replay. All prices are unadjusted CNY.

The caller supplies a market-wide calendar via the union of panel dates.
Open, adjustment ratio and optional trading flags must be known at the open.
No current-day close or amount goes into an opening trade. A ratio change
approximates total return by reinvestment, not exact dividend settlement.
"""
from dataclasses import dataclass
from math import floor, isfinite

import numpy as np
import pandas as pd


@dataclass
class _Position:
    close: float
    factor: float
    amount: float
    shares: int = 0
    pending: int = 0     # signed shares still needed under the latest signal
    stale: int = 0


def _fees(value, sell, date, cost):
    commission = max(5., value * .0003) * cost
    impact = value * .0005 * cost
    transfer = value * (.00001 if date >= 20220429 else .00002)
    stamp = value * (.0005 if date >= 20230828 else .001) if sell else 0.
    return commission, transfer, stamp, impact


def _band(code, date, st):
    digits = code.lower().removeprefix("sh").removeprefix("sz").lstrip(".")
    if digits.startswith("68") or (digits.startswith("30") and date >= 20200824):
        return .20
    return .05 if st and date < 20260706 else .10


def _round_lot(code, qty):
    star = code.lower().removeprefix("sh").lstrip(".").startswith("68")
    if star:
        return int(qty) if qty >= 200 else 0
    return int(qty // 100) * 100


def _checked_dates(panel, targets):
    idx = panel.index
    if (panel.empty or idx.names != ["date", "code"] or not idx.is_unique
            or any((level < 0).any() for level in idx.codes)):
        raise ValueError("expected unique (date, code) panel")
    dates = idx.unique("date").sort_values()
    if (not isinstance(dates, pd.DatetimeIndex) or dates.tz is not None
            or not dates.equals(dates.normalize())):
        raise ValueError("use local trading dates")
    for day, weights in targets.items():
        if (day not in dates or not isinstance(day, pd.Timestamp)
                or sum(weights.values()) > 1.000000001
                or any(not isinstance(c, str) or c not in idx.levels[1]
                       or not isfinite(w) or w < 0 for c, w in weights.items())):
            raise ValueError(f"invalid signal or weights at {day}")
    return dates


def replay(panel, targets, capital=1_000_000, cost=1):
    """Long only. Close targets replace all pending instructions.

    Retry blocked orders until replaced. Sells precede buys, with one order
    per name per open, so no intraday round trip is possible. No forced exit
    on the last day. The cost multiplier changes commission and impact only.
    """
    if not isfinite(capital) or capital <= 0 or not isfinite(cost) or cost < 0:
        raise ValueError("invalid capital or friction multiplier")
    dates = _checked_dates(panel, targets)
    if (not panel.index.is_monotonic_increasing
            or not panel.index.levels[0].is_monotonic_increasing):
        panel = panel.sort_index()
    cols = {}
    for key in ("open", "close", "amount", "factor", "limit_up", "limit_down",
                "pre_close", "tradable", "st", "delisted"):
        if key in panel or key in ("open", "close", "amount", "factor"):
            values = panel[key].to_numpy()
            cols[key] = (values if values.dtype.kind in "biuf" else
                         panel[key].to_numpy(dtype=float, na_value=np.nan))
    # Daily sparse lookup avoids a MultiIndex hash search for every holding.
    idx = panel.index
    date_ids, name_ids = idx.codes
    starts = np.searchsorted(date_ids, idx.levels[0].get_indexer(dates))
    names = {code: i for i, code in enumerate(idx.levels[1])}
    rows = np.empty(len(names), dtype=np.intp)
    cash = peak = previous = float(capital)
    book, ledger, orders = {}, [], []
    signal = None
    for day, first, end in zip(dates, starts, [*starts[1:], len(panel)]):
        rows.fill(-1)
        rows[name_ids[first:end]] = np.arange(first, end)
        date = day.year * 10000 + day.month * 100 + day.day
        traded = fees = loss = 0.
        instructions = []
        observations = {}
        for code in sorted(book.keys() | targets.get(day, {}).keys()):
            i = int(rows[names[code]])
            gone = i >= 0 and "delisted" in cols and cols["delisted"][i] == 1
            if i < 0 or gone or ("tradable" in cols and cols["tradable"][i] != 1):
                i = None
            observations[code] = i, gone
            if code not in book:
                continue
            p = book[code]
            if i is not None:
                factor = cols["factor"][i]
                if not isfinite(factor) or factor <= 0:
                    raise ValueError(f"invalid adjustment {day} {code}")
                if factor != p.factor:
                    ratio = factor / p.factor
                    p.close /= ratio
                    p.factor = factor
                    target = round((p.shares + p.pending) * ratio)
                    exact = p.shares * ratio
                    p.shares = floor(exact + 1e-9)
                    cash += max(0., exact - p.shares) * p.close  # fractional cash-in-lieu
                    p.pending = target - p.shares if p.pending else 0
            if not p.pending:
                continue
            price = cols["open"][i] if i is not None else np.nan
            sell = p.pending < 0
            blocked = ""
            if not isfinite(price) or price <= 0:
                blocked = "halt"
            else:
                ref = cols["pre_close"][i] if "pre_close" in cols else p.close
                if not isfinite(ref) or ref <= 0:
                    ref = p.close
                band = _band(code, date, "st" in cols and cols["st"][i] == 1)
                key = "limit_down" if sell else "limit_up"
                limit = cols[key][i] if key in cols else np.nan
                if not isfinite(limit) or limit <= 0:
                    limit = floor(ref * (1 - band if sell else 1 + band) * 100 + .50000001) / 100
                if (sell and price <= limit + 1e-7) or (not sell and price >= limit - 1e-7):
                    blocked = key
            qty = 0
            if not blocked:
                cap = int(p.amount * .01 / price)
                desired = min(abs(p.pending), cap)
                qty = desired if sell and desired == p.shares else _round_lot(code, desired)
                if not qty:
                    blocked = "capacity" if cap < abs(p.pending) else "lot"
                    if blocked == "lot":
                        p.pending = 0
            instructions.append((not sell, code, price, qty, blocked))

        # Proportional cash rationing for buys. Never spend blocked sale proceeds.
        wanted = sum(q * px + sum(_fees(q * px, False, date, cost))
                     for buy, _, px, q, _ in instructions if buy and q)
        for buy, code, price, qty, status in sorted(instructions):
            p = book[code]
            if buy and qty:
                # Reallocate cash freed by earlier whole-lot rounding.
                value = qty * price
                scale = cash / wanted if wanted > cash else 1.
                wanted -= value + sum(_fees(value, False, date, cost))
                if scale < 1:
                    qty = _round_lot(code, qty * scale)
                if not qty:
                    status = "cash"
            breakdown = (0.,) * 4
            value = 0.
            if qty:
                value = qty * price
                breakdown = _fees(value, not buy, date, cost)
                charge = sum(breakdown)
                delta = (-value if buy else value) - charge
                if cash + delta < 0:
                    qty, value, breakdown, status = 0, 0., (0.,) * 4, "cash"
                else:
                    cash += delta
                    fees += charge
                    traded += value
                    p.shares += qty if buy else -qty
                    p.pending -= qty if buy else -qty
                    status = "partial" if p.pending else "filled"
            orders.append((day, signal, code, "buy" if buy else "sell", qty, price,
                           value, *breakdown, sum(breakdown), status))

        # Mark at close. Stale positions still consume capital until written off.
        for code, (i, gone) in observations.items():
            close = cols["close"][i] if i is not None else np.nan
            p = book.get(code)
            if gone or not isfinite(close) or close <= 0:
                if p is not None:
                    p.stale += 1
                    if gone or p.stale > 60:
                        loss += p.shares * p.close
                        del book[code]
                continue
            amount, factor = cols["amount"][i], cols["factor"][i]
            if not isfinite(factor) or factor <= 0:
                raise ValueError(f"invalid adjustment {day} {code}")
            if p is None:
                p = book[code] = _Position(close, factor, 0.)
            p.close, p.stale = close, 0
            p.amount = amount if isfinite(amount) and amount > 0 else 0.
        equity = cash + sum(p.shares * p.close for p in book.values())
        peak = max(peak, equity)
        ledger.append((equity, equity / previous - 1 if previous else 0., equity / peak - 1,
                       cash, sum(p.shares > 0 for p in book.values()),
                       traded / previous if previous else 0., fees,
                       sum(p.stale > 0 and p.shares > 0 for p in book.values()), loss))
        previous = equity
        if day in targets:
            signal = day
            for code, p in book.items():
                weight = targets[day].get(code, 0.)
                goal = _round_lot(code, equity * weight / p.close)
                p.pending = goal - p.shares
        book = {c: p for c, p in book.items() if p.shares or p.pending}
    return (pd.DataFrame(ledger, index=dates, columns=[
                "equity", "returns", "drawdown", "cash", "positions", "turnover", "costs",
                "stale", "writeoff"]),
            pd.DataFrame(orders, columns=[
                "date", "signal_date", "code", "side", "quantity", "price", "notional",
                "commission", "transfer", "stamp", "impact", "costs", "status"]))
