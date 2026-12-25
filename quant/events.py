"""Discrete target arrivals and cash settlement for a linear perpetual."""

from numbers import Integral

import numpy as np
import pandas as pd


def replay(bars, signal, *, fee_bps=5, spread_bps=1, slippage_bps=2,
           delay_bars=2, participation=None, min_notional=0):
    """Rebalance at open t+delay_bars from a target generated after bar t.

    Target messages, not signed quantities, are queued. Resolve the difference
    against current inventory at arrival. Cancel any unfilled remainder.
    Terminal settlement is an accounting adjustment outside capacity limits.
    Prices are references, with spread and slippage charged separately.
    """
    idx = bars.index
    if (not isinstance(idx, pd.DatetimeIndex) or str(idx.tz) != "UTC"
            or len(idx) < 3 or not idx.is_monotonic_increasing or not idx.is_unique):
        raise ValueError("need ascending UTC bars")
    step = idx[1] - idx[0]
    ms = pd.Timedelta(milliseconds=1)
    if step <= 2 * ms or not ((idx[1:] - idx[:-1]) == step).all():
        raise ValueError("invalid time grid")
    if not signal.index.equals(idx) or not signal.isin([-1, 0, 1]).all():
        raise ValueError("invalid target")
    if not isinstance(delay_bars, Integral) or delay_bars < 2:
        raise ValueError("delay must include a full bar after decision")
    rates = np.array([fee_bps, spread_bps / 2, slippage_bps], dtype=float) / 10000
    if (not np.isfinite(rates).all() or rates.min() < 0
            or not np.isfinite(min_notional) or min_notional < 0):
        raise ValueError("invalid costs or order limit")
    prices = bars[["open", "close"]].to_numpy(dtype=float)
    funding = bars.funding.fillna(0).to_numpy(dtype=float)
    if not np.isfinite(prices).all() or prices.min() <= 0 or not np.isfinite(funding).all():
        raise ValueError("invalid price or funding")
    if participation is not None:
        volume = bars.volume.to_numpy(dtype=float)
        if not 0 <= participation <= 1 or not np.isfinite(volume).all() or volume.min() < 0:
            raise ValueError("invalid volume constraint")

    records, orders = [], []
    pending = {}
    equity = previous = peak = prices[0, 0]
    position = 0.
    for i, (now, (op, close), rate, target) in enumerate(zip(idx, prices, funding, signal)):
        carry = position * op * rate
        gross = position * (op - previous)
        delta = terminal = 0.
        if i in pending:
            decision, desired = pending.pop(i)
            request = desired - position
            if request:
                capacity = abs(request) if participation is None else volume[i-1] * participation
                delta = np.clip(request, -capacity, capacity)
                reason = ""
                if not delta or abs(delta) * op < min_notional:
                    reason = "NO_CAPACITY" if not delta else "MIN_NOTIONAL"
                    delta = 0.
                    status = "REJECTED"
                elif delta != request:
                    status, reason = "PARTIALLY_FILLED", "REMAINDER_CANCELLED"
                else:
                    status = "FILLED"
                position = desired if delta == request else position + delta
                orders.append(("target", decision, decision + ms, now - ms,
                               now if delta else pd.NaT, op if delta else np.nan,
                               request, delta, status, reason))
        gross += position * (close - op)
        if i == len(idx) - 1 and position:
            terminal = -position
            orders.append(("terminal", pd.NaT, pd.NaT, pd.NaT, now + step,
                           close, terminal, terminal, "FILLED", "ACCOUNTING_EXIT"))
        costs = rates * (abs(delta) * op + abs(terminal) * close)
        net = gross - carry - costs.sum()
        ret = net / equity
        equity += net
        if not np.isfinite(equity) or equity <= 0:
            raise ValueError("equity depleted or nonfinite")
        peak = max(peak, equity)
        records.append((target, position, delta, terminal, *costs, carry, costs.sum(),
                        gross, net, equity, ret, equity / peak - 1))
        previous = close
        if i + delay_bars < len(idx):
            pending[i + delay_bars] = (now + step, target)

    ledger = pd.DataFrame(records, index=idx, columns=[
        "signal", "position", "quantity_delta", "terminal_delta", "commission",
        "spread_cost", "slippage", "funding_cost", "transaction_costs", "gross_pnl",
        "net_pnl", "equity", "returns", "drawdown"])
    journal = pd.DataFrame(orders, columns=[
        "kind", "signal_time", "submit_time", "arrival_time", "fill_time", "fill_price",
        "requested_qty", "filled_qty", "status", "reason"])
    return ledger, journal
