"""Linear perpetual, one base unit, USDT ledger. No liquidation or capacity model."""

import numpy as np
import pandas as pd


def run(bars, signal, fee_bps=5, spread_bps=1, slippage_bps=2):
    """Use completed bar t at open t+2. Settle funding before rebalancing.

    Fill at the reference open plus separately charged friction. Exit any
    remaining position at the final close, independent of the last signals.
    """
    index = bars.index
    if (len(index) < 3 or not isinstance(index, pd.DatetimeIndex)
            or str(index.tz) != "UTC" or not index.is_monotonic_increasing
            or not index.is_unique):
        raise ValueError("need regular ascending UTC bars")
    step = index[1] - index[0]
    if not ((index[1:] - index[:-1]) == step).all():
        raise ValueError("irregular bars")
    if not signal.index.equals(index) or not signal.isin([-1, 0, 1]).all():
        raise ValueError("invalid or misaligned signal")
    op = bars["open"].astype(float)
    close = bars["close"].astype(float)
    funding = bars["funding"].fillna(0).astype(float)
    rates = np.asarray([fee_bps, spread_bps / 2, slippage_bps], dtype=float) / 10000
    if (not np.isfinite([op, close, funding]).all() or min(op.min(), close.min()) <= 0
            or not np.isfinite(rates).all() or rates.min() < 0):
        raise ValueError("invalid price, funding or cost")

    pos = signal.astype(float).shift(2, fill_value=0)
    prev = pos.shift(1, fill_value=0)
    delta = pos - prev
    terminal = pd.Series(0., index=index)
    terminal.iloc[-1] = -pos.iloc[-1]
    volume = delta.abs() * op + terminal.abs() * close
    friction = volume * rates.sum()
    funding_cost = prev * op * funding
    gross = prev * (op - close.shift(1, fill_value=op.iloc[0])) + pos * (close - op)
    net = gross - funding_cost - friction
    initial = op.iloc[0]
    equity = initial + net.cumsum()
    if (equity <= 0).any() or not np.isfinite(equity).all():
        raise ValueError("equity depleted or nonfinite")
    ret = net / equity.shift(1, fill_value=initial)
    drawdown = equity / equity.cummax() - 1
    ledger = pd.DataFrame(dict(
        signal=signal, position=pos, quantity_delta=delta, terminal_delta=terminal,
        commission=volume * rates[0], spread_cost=volume * rates[1],
        slippage=volume * rates[2], funding_cost=funding_cost,
        transaction_costs=friction, gross_pnl=gross, net_pnl=net,
        equity=equity, returns=ret, drawdown=drawdown,
    ))

    # Allocate the two sides of a reversal to distinct round trips.
    active = pos.ne(0)
    entry = active & pos.ne(prev)
    exit_bar = active & pos.ne(pos.shift(-1, fill_value=0))
    end = op.shift(-1, fill_value=close.iloc[-1])
    pnl = (pos * (end - op) - funding_cost.shift(-1, fill_value=0)
           - rates.sum() * (entry * op + exit_bar * end))
    trades = pnl[active].groupby(entry.cumsum()).sum()
    hours = step.total_seconds() / 3600
    periods = 365 * 24 / hours
    total = equity.iloc[-1] / initial - 1
    annual = (1 + total) ** (periods / len(ret)) - 1 if len(ret) >= periods else None
    market = close / close.shift(1, fill_value=initial) - 1
    beta = ret.cov(market) / market.var() if market.var() > 0 else None
    downside = np.sqrt((ret.clip(upper=0) ** 2).mean())
    losses = -trades[trades < 0].sum()
    metrics = dict(
        total_return=total, annualized_return=annual,
        sharpe=ret.mean() / ret.std() * np.sqrt(periods) if ret.std() else None,
        sortino=ret.mean() / downside * np.sqrt(periods) if downside else None,
        calmar=annual / -drawdown.min() if annual is not None and drawdown.min() < 0 else None,
        max_drawdown=drawdown.min(),
        profit_factor=trades[trades > 0].sum() / losses if losses else None,
        win_rate=(trades > 0).mean() if len(trades) else None,
        expectancy=trades.mean() if len(trades) else None,
        turnover=volume.sum() / initial,
        average_holding_hours=active.sum() * hours / len(trades) if len(trades) else None,
        transaction_costs=friction.sum(), funding_cost=funding_cost.sum(),
        market_beta=beta, alpha_per_bar=ret.mean() - beta * market.mean() if beta is not None else None,
    )
    return ledger, {"trade_count": len(trades),
                    **{k: float(v) if v is not None else None for k, v in metrics.items()}}
