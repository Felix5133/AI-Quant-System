"""Pre-open allocation experiment. The scheduler never receives auction prices."""
from hashlib import sha256
from math import fsum, isfinite

from scripts.r3_execution import _allocate, _reserve


def added_sets(plan):
    previous, added = set(), {}
    for day in sorted(plan):
        current = set(plan[day])
        added[day] = current-previous
        previous = current
    return added


def debit(order, date, cost):
    buy, _, _, high, qty, _ = order
    return _reserve(qty*high, date, cost) if buy and qty else 0.


def prioritize(pool, budget, date, cost, seed):
    def priority(order):
        key = f"{seed}|{date}|{order[1]}".encode("ascii")
        return sha256(key).digest(), order[1]
    accepted, remaining = {}, []
    for order in sorted(pool, key=priority):
        need = debit(order, date, cost)
        if need <= budget:
            accepted[order[1]] = order
            budget -= need
        else:
            remaining.append(order)
    for order in _allocate(sorted(remaining), budget, date, cost):
        accepted[order[1]] = order
    return accepted


class Scheduler:
    def __init__(self, plan, seed):
        self.added = added_sets(plan)
        self.seed = seed
        self.rows = []

    def freeze(self, instructions, budget, date, cost, signal, demand):
        if not isfinite(budget) or budget < -1e-6:
            raise ValueError("invalid opening budget")
        original = list(_allocate(instructions, budget, date, cost))
        names = self.added.get(signal, set())
        pool = [r for r in instructions if r[0] and r[1] in names and r[4]]
        limit = fsum(debit(r,date,cost) for r in original if r[1] in names)
        changed = {}
        if self.seed is not None and pool and fsum(debit(r,date,cost) for r in pool) > limit:
            changed = prioritize(pool, limit, date, cost, self.seed)
        final = [changed.get(r[1],r) for r in original]
        if (fsum(debit(r,date,cost) for r in final) > budget+1e-6
                or fsum(debit(r,date,cost) for r in final if r[1] in names) > limit+1e-6):
            raise ValueError("exceeded frozen budget")
        sizes = {r[1]:r[4] for r in instructions}
        for buy, code, _, high, qty, status in final:
            if not buy:
                continue
            pending, amount = demand[code]
            capacity = min(pending, int(amount*.001/high))
            if not 0 <= qty <= sizes[code] <= capacity:
                raise ValueError("invalid allocation")
            self.rows.append((date, code, pending, capacity, sizes[code], qty, high, status))
        return final
