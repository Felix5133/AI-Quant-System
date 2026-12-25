"""Finite, event-time research schedule. No trading or holdout capabilities."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .allocation import replay_weights
from .discovery import FAMILIES, discover, factor, generate
from .engine import run
from .events import replay
from .factors import forward
from .history import MONTHS, history
from .risk import guard
from .station import fingerprints, station
from .workflow import SYMBOLS, attempt, checked, report, save


def schedule():
    for start in range(4, len(MONTHS), 3):
        yield MONTHS[start-4:start-1], MONTHS[start-1], MONTHS[start:start+3]


def transition(state, metrics, ic):
    """A frozen version cannot recover from suspension without new validation."""
    if state == "retired":
        return state
    if state == "suspended" or metrics["max_drawdown"] <= -.20:
        return "retired"
    if metrics["max_drawdown"] <= -.10:
        return "suspended"
    if ic is None or ic <= 0 or metrics["total_return"] <= 0:
        return {"shadow":"warning","warning":"reduced","reduced":"suspended"}[state]
    return "shadow" if state == "warning" else state


def assess(prefix, sample, spec):
    """Compute only causal signals, then independently evaluate their cash flows."""
    context = pd.concat([prefix, sample])
    signal = generate(context, spec).loc[sample.index]
    cut = len(sample)//2
    pd.testing.assert_series_equal(signal.iloc[:cut], generate(context.iloc[:len(prefix)+cut], spec).iloc[-cut:])
    ledger, metrics = run(sample, signal)
    event, _ = replay(sample, signal)
    pd.testing.assert_frame_equal(ledger, event, check_dtype=False, atol=1e-8, rtol=1e-10)
    _, stress = run(sample, signal, fee_bps=10, spread_bps=2, slippage_bps=4)
    x = factor(context, spec).loc[sample.index] * spec["direction"]
    z = pd.concat([x, forward(sample, 6)], axis=1).dropna()
    z = z[z.index.hour % 6 == 0]
    ic = float(z.corr().iloc[0,1]) if len(z)>2 and z.nunique().min()>1 else None
    return ledger.returns, dict(metrics=metrics, ic=ic, double_cost=stress["total_return"])


def screen(check):
    m = check["metrics"]
    return (m["trade_count"] >= 3 and m["max_drawdown"] > -.10 and check["double_cost"] > 0
            and check["ic"] is not None and check["ic"] > 0)


def check_stop(root, deadline):
    if monotonic() >= deadline or (root / "STOP").exists():
        raise InterruptedError("batch stopped at job boundary")


def shadow(raw, log):
    targets = log.pivot(index="month", columns="candidate", values="weight")
    schedule_frame = targets.loc[raw.index.strftime("%Y-%m")].set_axis(raw.index)
    panel = raw[targets.columns]
    ledger, weights = replay_weights(panel, schedule_frame, 0)
    if (weights > schedule_frame + 1e-10).any().any():
        raise ValueError("exceeded precommitted weights")
    np.testing.assert_allclose((weights*panel).sum(axis=1)-ledger.allocation_cost,
                               ledger.net, atol=1e-12)
    return ledger, weights


def cycle(root, frames, train, valid, months, deadline):
    cycle_id = months[0]
    specs, states, past, rows, panels = {}, {}, {}, [], []
    for symbol, bars in frames.items():
        fit = bars.loc[train[0]:train[-1]]
        sample = bars.loc[valid].iloc[:-24]
        for family in FAMILIES:
            check_stop(root, deadline)
            key = f"{symbol}-{family}"
            path = root / f"trial-{cycle_id}-{key}.json"
            trial = dict(cycle=cycle_id, symbol=symbol, family=family, train=train,
                         validation=valid, deploy=False, status="failed")
            try:
                spec = discover(fit, family)
                trial["spec"] = spec
                series, check = assess(fit, sample, spec)
                state = "shadow" if screen(check) else "retired"
                trial.update(validation_result=check, status=state)
                specs[key], states[key], past[key] = spec, state, series
            except Exception as exc:
                trial["error"] = type(exc).__name__
                raise
            finally:
                save(path, trial)
    # Record every rejected control as well. Only prior-month decisions affect capital.
    previous = pd.DataFrame(past)
    for month in months:
        check_stop(root, deadline)
        proposals = pd.Series({k:{"shadow":.125,"warning":.125,"reduced":.0625,
                                  "suspended":0., "retired":0.}[v] for k,v in states.items()})
        safe, risk = guard(previous, proposals, 1., 1., 1.)
        save(root / f"decision-{month}.json", dict(states=states, risk=risk, weights=safe.to_dict(),
             version=cycle_id, through=str(previous.index[-1]), deployable=False))
        results = {}
        for symbol, bars in frames.items():
            sample = bars.loc[month]
            prefix = bars.loc[train[0]:].loc[lambda x:x.index < sample.index[0]]
            baseline = pd.Series(1, index=sample.index)
            results[symbol+"-hold"] = run(sample, baseline)[0].returns
            for family in FAMILIES:
                check_stop(root, deadline)
                key = f"{symbol}-{family}"
                series, check = assess(prefix, sample, specs[key])
                results[key] = series
                before = states[key]
                states[key] = transition(before,check["metrics"],check["ic"])
                rows.append(dict(month=month, cycle=cycle_id, candidate=key, before=before,
                    after=states[key], weight=safe[key], ic=check["ic"], double_cost=check["double_cost"],
                    **check["metrics"]))
        panel = pd.DataFrame(results)
        panels.append(panel)
        previous = panel[list(specs)].iloc[:-24]
    save(root / f"close-{cycle_id}.json", dict(last_states=states, action="expire_all_versions",
         next="new_research" if months[-1] != MONTHS[-1] else "budget_stop"))
    return rows, panels


def supervise(parent):
    status = json.loads(checked(parent,"status.json").read_bytes())
    if status != dict(mode="historical_benchmarks", deploy=False, live=False, continuous_hours=11664, passed=6):
        raise ValueError("paper controls not verified")
    expected = json.loads(checked(parent,"snapshots.json").read_bytes())
    frames = {s:history(s) for s in SYMBOLS}
    if fingerprints() != expected:
        raise ValueError("changed research data")
    if len(FAMILIES)*len(SYMBOLS)*len(list(schedule())) != 32:
        raise ValueError("unexpected search size")
    with attempt(parent, "search") as root, threadpool_limits(limits=1):
        save(root / "policy.json", dict(mode="event_time", deadline_seconds=300, trials=32,
             approval=False, deployment=False, families=FAMILIES, schedule=list(schedule())))
        save(root / "snapshots.json", expected)
        deadline = monotonic()+300
        rows, panels = [], []
        for train, valid, months in schedule():
            log, block = cycle(root, frames, train, valid, months, deadline)
            rows.extend(log)
            panels.extend(block)
        check_stop(root, deadline)
        raw = pd.concat(panels)
        report(root, raw)
        log = pd.DataFrame(rows)
        log.to_csv(root / "lifecycle.csv", index=False)
        ledger, weights = shadow(raw, log)
        ledger.to_csv(root / "shadow.csv")
        weights.to_csv(root / "weights.csv")
        save(root / "shadow.json", dict(net=float(ledger.equity.iloc[-1]-1),
             max_drawdown=float(ledger.drawdown.min()), active_hours=int((ledger.gross>0).sum()),
             passed_screen=int(((log.before=="shadow") & (log.month==log.cycle)).sum()),
             expired_or_retired=32, research_only=True))
        check_stop(root, deadline)
        save(root / "status.json", dict(trials=32, observations=len(raw), research_only=True,
             deployed=0, reason="schedule_complete", final_holdout=False))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parent",type=Path,nargs="?")
    parent = parser.parse_args().parent or station()
    from .paper_report import paper_report
    from .research_report import research_report
    paper_report(parent)
    research_report(supervise(parent))
