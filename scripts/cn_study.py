"""Fixed research family. Runs locally against fingerprinted source snapshots."""
from pathlib import Path
import numpy as np
import pandas as pd

from quant.workflow import attempt
from quant.research import save, digest
from quant.statistics import evaluate
from scripts.cn_execution import replay
from scripts.cn_selection import BANDS, FACTORS, RULES, choose
from scripts.cn_universe import DATA, prepare

PHASES = {"early": ("2020","2022"), "late": ("2023","2025"), "all": ("2020","2025")}


def diagnostics(pool, labels):
    frame = pool.join(labels, on=["date", "code"])
    outputs = []
    for (date, band), group in frame.groupby(["date", "band"], observed=True):
        for key in FACTORS + ["equal"]:
            ranks = group[key].rank(pct=True)
            y = group.forward
            outputs.append(dict(date=date, band=band, factor=key, names=len(group),
                rank_ic=ranks.corr(y.rank()), bottom=y[ranks <= .2].mean(),
                top=y[ranks > .8].mean(), mean=y.mean()))
    return pd.DataFrame(outputs)


def metrics(ledger, orders, benchmark):
    r = ledger.returns
    w = (1+r).cumprod()
    dd = (w / w.cummax().clip(lower=1) - 1).min()
    months = len(benchmark)
    a = len(r)*12/months
    annual = w.iloc[-1] ** (12/months) - 1
    down = np.sqrt(r.clip(upper=0).pow(2).mean())
    monthly = (1+r).groupby(r.index.to_period("M")).prod()-1
    m = pd.Series(benchmark.values, index=benchmark.index.to_period("M"))
    beta = monthly.cov(m)/m.var()
    return dict(net=w.iloc[-1]-1, annual=annual, sharpe=r.mean()/r.std()*np.sqrt(a),
        sortino=r.mean()/down*np.sqrt(a) if down else np.nan, drawdown=dd,
        calmar=annual/-dd if dd else np.nan, trades=orders.quantity.gt(0).sum(),
        turnover_year=ledger.turnover.sum()*12/months, fees=ledger.costs.sum(),
        profit_factor_day=-r[r>0].sum()/r[r<0].sum(), wins_day=r.gt(0).mean(),
        expectancy_day=r.mean(), cash=(ledger.cash/ledger.equity).mean(),
        avg_names=ledger.positions.mean(), writeoff=ledger.writeoff.sum(), beta_300=beta,
        intercept_month=monthly.mean()-beta*m.mean())


def summarize(root, ledgers, orders, benchmark):
    returns = pd.DataFrame({k: v.returns for k,v in ledgers.items()})
    returns = returns.loc["2020":]
    monthly = (returns+1).groupby(returns.index.to_period("M")).prod()-1
    if not monthly.index.equals(benchmark.index.to_period("M")):
        raise ValueError("benchmark misaligned")
    monthly.index = benchmark.index
    monthly.to_csv(root / "returns.csv")
    summary, inference = [], {}
    for phase,(start,end) in PHASES.items():
        bm = benchmark.loc[start:end]
        sample = monthly.loc[start:end]
        def annual(x):
            return (1+x).prod()**(12/len(x))-1
        for key, ledger in ledgers.items():
            band, rule = key.split("/")
            order = orders[key].set_index("date").sort_index().loc[start:end]
            row = metrics(ledger.loc[start:end], order, bm["000300"])
            row.update(phase=phase, band=band, rule=rule, control=annual(sample[band+"/control"]),
                pool=annual(bm["pool_"+band]), broad=annual(bm["broad_"+band]),
                csi500=annual(bm["000905"]), csi1000=annual(bm["000852"]))
            summary.append(row)
        for ref in ["control", "pool"]:
            deltas = {}
            for b in BANDS:
                baseline = sample[b+"/control"] if ref=="control" else bm["pool_"+b]
                for rule in [*FACTORS,"equal","buffer"]:
                    k = b+"/"+rule
                    deltas[k] = sample[k] - baseline
            table = pd.DataFrame(deltas)
            stats = evaluate(table.to_numpy())
            stats.update(names=list(table), mean_monthly=table.mean().to_dict())
            inference[phase+"/"+ref] = stats
    save(root / "inference.json", inference)
    result = pd.DataFrame(summary)
    result.to_csv(root / "summary.csv", index=False)
    print(result.loc[result.phase.eq("late"), ["band","rule","annual","drawdown",
          "sharpe","turnover_year","control","pool","cash"]].round(4).to_string(index=False))


def run(root):
    paths = [Path("docs/CN_SELECTION.md"), *Path("scripts").glob("cn_*.py"),
             Path("scripts/ashare_indices.py"), *DATA.glob("*/manifest.json"),
             *(DATA / "financial").rglob("*.json")]
    save(root / "protocol.json", dict(sources={p.as_posix():digest(p) for p in paths},
         deploy=False, sealed=False, rules=RULES, bands=BANDS, periods=PHASES, limit=32))
    panel, pool, signals, outcomes, benchmarks = prepare(root)
    diagnostics(pool, outcomes).to_csv(root / "ic.csv", index=False)
    ledgers, logs, decisions = {}, {}, []
    for band in BANDS:
        sample = pool[pool.band.eq(band)]
        for rule in RULES:
            key = band + "/" + rule
            targets = choose(sample, signals, rule)
            decisions.extend((key, d, c, w) for d,weig in targets.items() for c,w in weig.items())
            ledger, orders = replay(panel, targets, cost=2 if rule=="stress" else 1)
            if (orders.date <= orders.signal_date).any() or (ledger.cash < 0).any():
                raise ValueError("invalid account or timing")
            np.testing.assert_allclose(ledger.costs.sum(), orders.costs.sum())
            np.testing.assert_allclose((1+ledger.returns).cumprod()*1e6, ledger.equity)
            ledgers[key], logs[key] = ledger, orders
        print("replayed", band, flush=True)
    pd.DataFrame(decisions, columns=["strategy","date","code","weight"]).to_parquet(
        root/"targets.parquet", index=False)
    pd.concat(ledgers, names=["strategy"]).reset_index().to_parquet(root/"daily.parquet", index=False)
    pd.concat(logs, names=["strategy"]).reset_index(level=0).to_parquet(root/"orders.parquet", index=False)
    summarize(root, ledgers, logs, benchmarks)


if __name__ == "__main__":
    with attempt(Path("cn-equity"), "cn_fixed_selection") as output:
        run(output)
