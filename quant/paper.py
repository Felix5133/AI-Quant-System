"""Single-writer hourly historical simulation. No transport or account access."""
from collections import deque
from decimal import Decimal, ROUND_DOWN
from hashlib import sha256

import numpy as np
import pandas as pd

from .risk import PaperBook


HOUR = pd.Timedelta(hours=1)
MS = pd.Timedelta(milliseconds=1)
LOT = Decimal("1e-8")
ORDER_COLUMNS = ["key", "symbol", "kind", "signal_time", "submit_time", "arrival_time",
                 "fill_time", "fill_price", "limit_price", "requested_qty", "filled_qty",
                 "reduce_only", "status", "reason"]


class _HourlyBook(PaperBook):
    @property
    def risk_state(self):
        with self._lock:
            return self._blocked()

    def settle(self, cost):
        with self._lock:
            self._equity -= cost
            self._check_limits()

    def rollover(self):
        # All orders are IOC. An earlier date cannot recur in an ordered session.
        with self._lock:
            if self._pending():
                raise RuntimeError("unsettled IOC")
            self._orders.clear()
            self._fills.clear()
        self.new_day()


class Session:
    """Append contiguous archived chunks. A fault requires verified prefix replay."""
    def __init__(self, symbol, *, participation=.001, initial=10000):
        if symbol not in ("BTCUSDT", "ETHUSDT", "TEST") or not 0 < participation <= 1:
            raise ValueError("invalid simulation settings")
        self.symbol = symbol
        self.book = _HourlyBook(initial)
        self.participation = Decimal(str(participation))
        self.peak = self.book.equity
        self.qty = self.capacity = Decimal(0)
        self.pending = deque()
        self.next_time = None
        self.failed = False
        self._reported = ""
        self._digest = sha256(repr((symbol, participation, initial)).encode())

    def checkpoint(self):
        if self.failed or self.next_time is None:
            raise RuntimeError("no valid checkpoint")
        return self._digest.hexdigest()

    @classmethod
    def restore(cls, symbol, bars, signal, checkpoint, *, limit=None, **settings):
        session = cls(symbol, **settings)
        session.append(bars, signal, limit=limit)
        if checkpoint != session.checkpoint():
            raise ValueError("replay drift")
        return session

    def append(self, bars, signal, *, limit=None):
        if self.failed or self.book.risk_state == "unavailable":
            self.failed = True
            raise RuntimeError("session stopped")
        try:
            return self._process(bars, signal, limit)
        except Exception:
            self.failed = True
            self.book.disconnect()
            raise

    def _process(self, bars, signal, limit):
        index = bars.index
        if (bars.empty or not isinstance(index, pd.DatetimeIndex) or str(index.tz) != "UTC"
                or not index.equals(index.floor("h")) or not (index[1:]-index[:-1] == HOUR).all()
                or self.next_time is not None and self.next_time != index[0]
                or not signal.index.equals(index) or not signal.isin([-1, 0, 1]).all()):
            raise ValueError("invalid hourly grid or signal")
        if ("funding" not in bars or not bars.funding.dropna().index.equals(index[index.hour%8 == 0])
                or not np.isfinite(bars.funding.dropna()).all()):
            raise ValueError("invalid funding schedule")
        data = bars[["open", "close", "volume"]].to_numpy(float)
        if not np.isfinite(data).all() or data[:, :2].min() <= 0 or data[:, 2].min() < 0:
            raise ValueError("invalid market data")
        if limit is None:
            limit = pd.Series(np.nan, index=index)
        if (not limit.index.equals(index) or not np.isfinite(limit.dropna()).all()
                or (limit.dropna() <= 0).any()):
            raise ValueError("invalid limit")
        ledger, orders = [], []
        for now, (op, close, volume), fee, side, px in zip(
                index, data, bars.funding.fillna(0), signal, limit):
            before = self.book.equity
            if self.next_time is None:
                self.previous = op
                self.unit = (Decimal(str(before))/10/Decimal(str(op))).quantize(LOT, ROUND_DOWN)
                if not self.unit:
                    raise ValueError("size below simulated precision")
            elif now.hour == 0:
                self.book.rollover()
            self.next_time = now + HOUR
            prior = self.qty
            funding = prior * Decimal(str(op)) * Decimal(str(fee))
            self.book.mark(self.symbol, op)
            self.book.settle(funding)
            if not self.book.risk_state:
                self._reported = ""
            if len(self.pending) == 2:
                decision, direction, price = self.pending.popleft()
                self._match(now, op, decision, direction*self.unit, price, orders)
            self.pending.append((self.next_time, int(side), None if pd.isna(px) else float(px)))
            self.capacity = (Decimal(str(volume))*self.participation).quantize(LOT, ROUND_DOWN)
            self.book.mark(self.symbol, close)
            gross = float(prior)*(op-self.previous) + float(self.qty)*(close-op)
            costs = abs(float(self.qty-prior))*op*.00075
            net = gross-costs-float(funding)
            equity = self.book.equity
            if equity <= 0 or not np.isclose(before+net, equity, atol=1e-8, rtol=1e-12):
                raise RuntimeError("cash reconciliation failed")
            if not self.book.reconcile({self.symbol:self.qty}):
                raise RuntimeError("position reconciliation failed")
            self.peak = max(self.peak, equity)
            ledger.append((int(side), float(self.qty), gross, costs, float(funding),
                           net, equity, net/before, equity/self.peak-1, self.book.risk_state))
            self.previous = close
            self._digest.update(repr((now.value, float(op), float(close), float(volume),
                                      float(fee), self.pending[-1][1:], ledger[-1])).encode())
        return (pd.DataFrame(ledger, index=index, columns=[
            "signal", "position", "gross_pnl", "transaction_costs", "funding_cost",
            "net_pnl", "equity", "returns", "drawdown", "risk_state"]),
            pd.DataFrame(orders, columns=ORDER_COLUMNS))

    def _match(self, now, op, decision, target, limit, orders):
        # Opposite targets must first close the existing position. Share volume across legs.
        for leg in range(2):
            if target == self.qty:
                return
            reduction = self.qty*(target-self.qty) < 0
            if not reduction and self._reported and self._reported == self.book.risk_state:
                return
            request = -self.qty if reduction else target-self.qty
            key = f"{self.symbol}-{now.value}-{leg}"
            order = self.book.submit(key, self.symbol, request, op, bool(reduction))
            reason = order.reason
            if order.status == "REJECTED" and reason == self.book.risk_state:
                self._reported = reason
            if order.status == "NEW":
                if limit is not None and (op-limit)*float(request) > 0:
                    reason = "LIMIT_NOT_MARKETABLE"
                elif self.capacity <= 0:
                    reason = "NO_CAPACITY"
                else:
                    size = min(self.capacity, abs(request))
                    order = self.book.fill(key, key, size, op)
                    if order.status == "PARTIALLY_FILLED":
                        reason = "REMAINDER_CANCELED"
                    elif order.status == "CANCELED":
                        reason = "RISK_RECHECK"
                if order.status == "PARTIALLY_FILLED":
                    self.book.cancel(key)
                if order.status == "NEW":
                    order = self.book.cancel(key)
            filled = order.filled.copy_sign(request)
            self.capacity -= abs(filled)
            self.qty += filled
            orders.append((key, self.symbol, "market" if limit is None else "limit",
                           decision, decision+MS, now-MS, now if filled else pd.NaT,
                           op if filled else np.nan, limit, float(request), float(filled),
                           bool(reduction), order.status, reason))
            if order.status != "FILLED":
                return


def replay(bars, signal, symbol, *, limit=None, participation=.001, initial=10000):
    """No terminal liquidation. Mark remaining inventory at the last close."""
    return Session(symbol, participation=participation, initial=initial).append(
        bars, signal, limit=limit)
