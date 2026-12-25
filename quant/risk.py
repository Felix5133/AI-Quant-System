"""Offline research limits. No exchange credentials, transport or deployment."""
from dataclasses import dataclass, replace
from decimal import Decimal
from threading import Lock

import numpy as np
import pandas as pd


def guard(history, weights, equity, peak, day_start):
    """Long-only strategy allocations. Supply only hourly returns known at decision time."""
    empty = pd.Series(0., index=weights.index)
    blocked = dict(gross=0., var=0., cvar=0., stress=0., annual_vol=0.)
    if (not history.columns.is_unique or not weights.index.is_unique
            or not history.index.is_monotonic_increasing or not history.index.is_unique
            or len(history) < 48 or weights.empty
            or set(history.columns) != set(weights.index)):
        return empty, dict(blocked, reasons=["invalid_history"])
    try:
        x = history.to_numpy(dtype=float)
        w = weights.reindex(history.columns).to_numpy(dtype=float, copy=True)
        state = np.array([equity, peak, day_start], dtype=float)
    except (ValueError, TypeError, OverflowError):
        return empty, dict(blocked, reasons=["invalid_input"])
    if (not np.isfinite(x).all() or not np.isfinite(w).all() or not np.isfinite(state).all()
            or state.min() <= 0 or peak < max(equity, day_start)
            or x.min() <= -1 or x.max() > 100 or w.min() < 0):
        return empty, dict(blocked, reasons=["invalid_input"])
    reasons = []
    if equity <= day_start * .98:
        reasons.append("daily_loss")
    if equity <= peak * .90:
        reasons.append("drawdown")
    if reasons:
        return empty, dict(blocked, reasons=reasons)
    if w.max() > .25:
        w = np.minimum(w, .25)
        reasons.append("concentration")
    if w.sum() > 1:
        w /= w.sum()
        reasons.append("gross")
    centered = x - x.mean(axis=0)
    norm = np.linalg.norm(centered, axis=0)
    if np.any((norm == 0) & (w > 0)):
        w[norm == 0] = 0
        reasons.append("constant")
    normalized = centered / np.where(norm > 0, norm, 1)
    cluster = ((np.abs(normalized.T @ normalized) >= .85) @ w).max()
    if cluster > .4:
        w *= .4 / cluster
        reasons.append("correlation")
    losses = np.sort(-(x @ w))[::-1]
    # Integrate the worst 2.5% of empirical losses, including fractional boundary mass.
    count, fraction = divmod(len(losses) / 40, 1)
    k = int(count)
    var = max(0., losses[k])
    cvar = max(0., (losses[:k].sum() + losses[k]*fraction) / (k+fraction))
    vol = losses.std(ddof=1) * np.sqrt(365*24)
    stress = .1 * w.sum()
    scale = 1.
    for metric, limit, reason in ((vol, .15, "volatility"), (cvar, .01, "tail"),
                                  (stress, .08, "stress")):
        if metric > limit:
            scale = min(scale, limit/metric)
            reasons.append(reason)
    safe = pd.Series(w*scale, index=history.columns).reindex(weights.index)
    return safe, dict(reasons=reasons, gross=float(safe.sum()), var=float(var*scale),
                      cvar=float(cvar*scale), stress=float(stress*scale),
                      annual_vol=float(vol*scale))


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (float, int, Decimal, np.number)):
        raise ValueError("numeric input required")
    number = Decimal(str(value))
    if not number.is_finite() or abs(number) > Decimal("1e15"):
        raise ValueError("nonfinite or excessive value")
    return number


@dataclass(frozen=True)
class Order:
    key: str
    symbol: str
    quantity: Decimal
    reference: Decimal
    reduce_only: bool
    status: str = "NEW"
    filled: Decimal = Decimal(0)
    reason: str = ""

    @property
    def remaining(self):
        return abs(self.quantity) - self.filled


class PaperBook:
    """Single-process signed linear positions. Calls are serialized per book.

    The caller supplies marks and triggers new_day at UTC boundaries. Fees include
    simulated spread and slippage. No funding or liquidation matching here.
    """

    def __init__(self, equity):
        self._equity = self._peak = self._day = _number(equity)
        if self._equity <= 0:
            raise ValueError("positive equity required")
        self._lock = Lock()
        self._qty, self._marks, self._orders, self._fills = {}, {}, {}, {}
        self._halted, self._connected, self._synced = False, True, True
        self._daily_stop = self._drawdown_stop = False

    @property
    def positions(self):
        with self._lock:
            return {s: float(q) for s, q in self._qty.items() if q}

    @property
    def equity(self):
        with self._lock:
            return float(self._equity)

    def _pending(self):
        return [o for o in self._orders.values() if o.status in ("NEW", "PARTIALLY_FILLED")]

    def _cancel(self, order):
        if order.status in ("NEW", "PARTIALLY_FILLED"):
            order = replace(order, status="CANCELED")
            self._orders[order.key] = order
        return order

    def _cancel_all(self):
        for order in self._pending():
            self._cancel(order)

    def halt(self):
        with self._lock:
            self._halted = True
            self._cancel_all()

    def disconnect(self):
        with self._lock:
            self._connected = self._synced = False
            self._cancel_all()

    def reconcile(self, positions):
        with self._lock:
            self._synced = False
            self._cancel_all()
            actual = {s: _number(q) for s, q in positions.items()}
            self._synced = ({s:q for s,q in actual.items() if q}
                            == {s:q for s,q in self._qty.items() if q})
            self._connected = True
            return self._synced

    def new_day(self):
        with self._lock:
            self._day = self._equity
            self._daily_stop = False

    def _check_limits(self):
        self._peak = max(self._peak, self._equity)
        self._daily_stop |= self._equity <= self._day * Decimal(".98")
        self._drawdown_stop |= self._equity <= self._peak * Decimal(".90")
        if self._blocked():
            for order in self._pending():
                if not order.reduce_only:
                    self._cancel(order)

    def _mark(self, symbol, price):
        self._equity += self._qty.get(symbol, 0) * (price-self._marks.get(symbol, price))
        self._marks[symbol] = price

    def mark(self, symbol, price):
        with self._lock:
            value = _number(price)
            if value <= 0:
                raise ValueError("invalid mark")
            self._mark(symbol, value)
            self._check_limits()

    def _blocked(self):
        if self._halted or not self._connected or not self._synced:
            return "unavailable"
        gross = sum(abs(q)*self._marks[s] for s,q in self._qty.items())
        if self._equity <= gross * Decimal(".05"):
            return "margin"
        if self._daily_stop or self._drawdown_stop:
            return "loss_limit"
        return ""

    def _reject(self, order, price, fee=Decimal(0)):
        if self._halted or not self._synced or not self._connected:
            return "unavailable"
        symbol = order.symbol
        pos = self._qty.get(symbol, 0)
        pending = [o for o in self._pending() if o.key != order.key]
        same = [o for o in pending if o.symbol == symbol]
        if order.reduce_only:
            reserved = sum(o.remaining for o in same)
            if (pos * order.quantity >= 0 or reserved + order.remaining > abs(pos)
                    or any(not o.reduce_only for o in same)):
                return "reduce_only"
            return ""
        if any(o.reduce_only for o in same):
            return "reduction_pending"
        if reason := self._blocked():
            return reason
        # Conservative gross reservations. Opposing orders never release headroom.
        exposure = {s:abs(q)*self._marks[s] for s,q in self._qty.items()}
        for o in pending:
            if not o.reduce_only:
                exposure[o.symbol] = exposure.get(o.symbol, 0) + o.remaining * max(
                    o.reference, self._marks.get(o.symbol, o.reference))
        exposure[symbol] = exposure.get(symbol, 0) + order.remaining * max(
            price, self._marks.get(symbol, price))
        available = self._equity - fee
        if max(exposure.values()) > available * Decimal(".25"):
            return "position"
        if sum(exposure.values()) > available:
            return "gross"
        return ""

    def submit(self, key, symbol, quantity, price, reduce_only=False):
        with self._lock:
            qty, px = _number(quantity), _number(price)
            if (not isinstance(key, str) or not key.strip() or not isinstance(symbol, str)
                    or not symbol.strip() or not qty or px <= 0 or type(reduce_only) is not bool):
                raise ValueError("invalid order")
            order = Order(key, symbol, qty, px, reduce_only)
            existing = self._orders.get(key)
            if existing:
                if replace(existing, status="NEW", filled=Decimal(0), reason="") != order:
                    raise ValueError("conflicting order ID")
                return existing
            reason = self._reject(order, px)
            if reason:
                order = replace(order, status="REJECTED", reason=reason)
            self._orders[key] = order
            return order

    def cancel(self, key):
        with self._lock:
            return self._cancel(self._orders[key])

    def fill(self, key, trade_id, quantity, price):
        with self._lock:
            qty, px = _number(quantity), _number(price)
            order = self._orders[key]
            if not isinstance(trade_id, str) or not trade_id.strip() or qty <= 0 or px <= 0:
                raise ValueError("invalid execution")
            if trade_id in self._fills:
                if self._fills[trade_id] != (key, qty, px):
                    raise ValueError("conflicting trade ID")
                return order
            if order.status not in ("NEW", "PARTIALLY_FILLED") or qty > order.remaining:
                raise ValueError("not executable")
            self._mark(order.symbol, px)
            self._check_limits()
            fee = qty*px*Decimal(".00075")
            if self._reject(order, px, fee):
                return self._cancel(order)
            self._qty[order.symbol] = self._qty.get(order.symbol, 0) + qty.copy_sign(order.quantity)
            self._equity -= fee
            status = "FILLED" if qty == order.remaining else "PARTIALLY_FILLED"
            order = replace(order, status=status, filled=order.filled + qty)
            self._orders[key] = order
            self._fills[trade_id] = key, qty, px
            self._check_limits()
            return self._orders[key]
