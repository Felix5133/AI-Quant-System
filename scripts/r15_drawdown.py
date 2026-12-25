"""Read-only daily drawdown, exposure and holdings diagnostics for the small band."""
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.ashare_indices import ROOT as INDEX, load_indices
from scripts.r3_sector import load_sector
from scripts.r4_attribution import RUN, ROOT, outcomes, constituents
from scripts.r11_buy import advance
from scripts.r12_stress import check_path, membership, quotes
from scripts.r14_cash import PRIOR

R4 = Path("experiments/41b0019e21324f788d30c588d9a77fd1")
KEY = "100-200/timely"


def episode(equity):
    if (not equity.index.is_unique or not equity.index.is_monotonic_increasing
            or not np.isfinite(equity).all() or (equity <= 0).any()):
        raise ValueError("invalid equity")
    draw = equity/equity.cummax()-1
    if draw.min() >= 0:
        raise ValueError("no drawdown")
    trough = draw.idxmin()
    peak = draw.loc[:trough].loc[lambda s:s.eq(0)].index[-1]
    recovered = equity.loc[trough:].ge(equity.loc[peak])
    return peak, trough, recovered.idxmax() if recovered.any() else None


def regime(close):
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("invalid index")
    avg = close.rolling(200).mean()
    vol = close.pct_change(fill_method=None).rolling(20).std()
    threshold = vol.shift().rolling(252).median()
    trend = np.where(close >= avg,"above","below")
    labels = pd.Series(trend,index=close.index) + np.where(vol > threshold,"_high","_low")
    return labels.where(avg.notna() & threshold.notna()).shift()


def beta(net, market):
    if not net.index.equals(market.index):
        raise ValueError("unaligned returns")
    variance = market.rolling(120).var()
    return (net.rolling(120).cov(market)/variance.where(variance > 0)).shift()


def shadow(stocks, marks):
    pieces = []
    for end, group in stocks.groupby("month"):
        signal = group.date.drop_duplicates().item()
        prices = marks.loc[signal:end,group.code].fillna(0.)
        if prices.index[0]!=signal or prices.index[-1]!=end or prices.iloc[0].min()<=0:
            raise ValueError("invalid marks")
        nav = prices.div(prices.iloc[0]).to_numpy() @ group[["pool_weight","weight"]].to_numpy()
        if not np.isfinite(nav).all() or (nav <= 0).any():
            raise ValueError("invalid benchmark NAV")
        pieces.append(pd.DataFrame(nav[1:]/nav[:-1]-1, index=prices.index[1:], columns=["pool","target"]))
    return pd.concat(pieces,verify_integrity=True)


def holdings_pnl(book, orders, panel, sectors, peak, trough):
    check_path(book,orders)
    by_day = dict(tuple(orders.groupby("date")))
    empty = orders.iloc[:0]
    state, rows = {}, []
    days = book.index[1:book.index.get_loc(trough)+1]
    for _, block in book.loc[days].groupby(days.to_period("M")):
        signal = book.index[book.index.get_loc(block.index[0])-1]
        mapping = sectors[signal][0]
        data = quotes(panel.loc[block.index[0]:block.index[-1]])
        for day in block.index:
            trades = by_day.get(day,empty)
            before = {c:n*p for c,(n,_,p,_) in state.items()}
            fractions = {}
            for code,(n,factor,price,_) in state.items():
                row = data.get((day,code))
                if row and row.tradable and not row.delisted and row.factor != factor:
                    ratio = row.factor/factor
                    exact = n*ratio
                    fractions[code] = max(0.,exact-np.floor(exact+1e-9))*price/ratio
            advance(state,[day],data,trades,book)
            if len(state)!=book.at[day,"positions"]:
                raise ValueError("inventory mismatch")
            if day <= peak:
                continue
            after = {c:n*p for c,(n,_,p,_) in state.items()}
            cash = {r.code:(r.notional if r.side=="sell" else -r.notional)-r.costs
                    for r in trades.itertuples() if r.quantity>0}
            for code in sorted(before.keys() | after.keys() | cash.keys()):
                fraction = fractions.get(code,0.)
                pnl = after.get(code,0.)-before.get(code,0.)+cash.get(code,0.)+fraction
                rows.append((day,code,mapping.get(code,"unmapped"),pnl,fraction))
    table = pd.DataFrame(rows,columns=["date","code","sector","pnl","fraction_cash"])
    gross = book.equity.diff().loc[days[days>peak]]
    residual = gross-table.groupby("date").pnl.sum().reindex(gross.index,fill_value=0.)
    if not np.isfinite(residual).all() or residual.abs().max()>1e-5:
        raise ValueError("unreconciled cash, check fractional shares")
    table["contribution"] = table.pnl/book.at[peak,"equity"]
    return table


def run(dest):
    paths = [p/"complete.json" for p in (RUN,ROOT,PRIOR,R4)]
    paths += [INDEX/"manifest.json",Path("data/ashare/r3_sector/manifest.json"),Path("docs/SPEC/CN_ROUND15.md")]
    paths += [Path("scripts")/(s+".py") for s in
              "r15_drawdown r4_attribution r3_sector r11_buy r12_stress ashare_indices".split()]
    save(dest/"plan.json",dict(inputs={str(p):digest(p) for p in paths},holdout=False,deploy=False))
    def prior(name):
        return pd.read_parquet(checked(PRIOR,name+".parquet"),filters=[("model","=","base"),("cost","=",1)])
    book = prior("daily").set_index("date").drop(columns=["model","cost"])
    r3 = pd.read_parquet(checked(RUN,"daily.parquet"),filters=[("strategy","=",KEY)])
    pd.testing.assert_frame_equal(book,r3.set_index("date").loc[:"2025",book.columns],check_exact=True)
    peak,trough,recovery = episode(book.equity)
    dates = book.index[1:]
    sample = pd.read_parquet(checked(RUN,"sample.parquet"),filters=[("band","=","100-200")])
    sample = sample[sample.date < "2025-12-01"]
    targets = pd.read_parquet(checked(RUN,"targets.parquet"),filters=[("strategy","=",KEY)])
    pool, marks = outcomes(sample)
    stocks = constituents(pool,targets[targets.date < "2025-12-01"])
    daily = shadow(stocks,marks)
    if not daily.index.equals(dates):
        raise ValueError("missing days")
    daily["net"] = book.returns
    reference = pd.read_csv(checked(R4,"monthly.csv"),parse_dates=["month"])
    ref = reference[reference.strategy.eq(KEY)].set_index("month").loc["2020":"2025"]
    compound = (1+daily).groupby(dates.to_period("M")).prod()-1
    if len(ref)!=72 or not ref.index.to_period("M").equals(compound.index):
        raise ValueError("missing months")
    np.testing.assert_allclose(compound,ref[["benchmark","target","net"]],rtol=0,atol=1e-11)
    indices = load_indices()
    for code, df in indices.items():
        prices = df.close.loc[:dates[-1]]
        if not prices.loc[book.index[0]:].index.equals(book.index):
            raise ValueError("index calendar mismatch")
        daily[code] = prices.pct_change(fill_method=None)
        daily["beta_"+code] = beta(daily.net,daily[code])
    daily["state"] = regime(indices["000852"].close.loc[:dates[-1]])
    if daily.state.isna().any() or not np.isfinite(daily.filter(like="beta_").iloc[120:]).all().all():
        raise ValueError("incomplete diagnostics")
    daily["decline"] = (dates>peak)&(dates<=trough)
    slump = daily[daily.decline]
    total = (1+slump[["net","pool","target",*indices]]).prod()-1
    initial = book.at[peak,"equity"]
    fees = book.costs.loc[slump.index].sum()
    market = total["000852"]
    bridge = dict(market=market,pool_gap=total.pool-market,target_gap=total.target-total.pool,
                  implementation=total.net+fees/initial-total.target,cost=-fees/initial)
    np.testing.assert_allclose([sum(bridge.values()),total.net],book.drawdown.min(),atol=1e-12,rtol=0)
    orders = prior("orders")
    panel = pd.read_parquet(checked(ROOT,"market.parquet"))
    panel = panel[panel.index.get_level_values("code").isin(orders.code.unique())]
    pnl = holdings_pnl(book,orders,panel,membership(sample,load_sector()),peak,trough)
    for key in ["sector","code"]:
        amounts = pnl.groupby(key)[["pnl","contribution"]].sum().sort_values("pnl")
        np.testing.assert_allclose(amounts.contribution.sum(),total.net,atol=1e-10,rtol=0)
        amounts.to_csv(dest/(key+".csv"))
    rows = []
    for state,g in daily.groupby("state"):
        down = g[g.decline]
        rows.append(dict(state=state,days=len(g),mean_bp=g.net.mean()*1e4,
            market_bp=g["000852"].mean()*1e4,downside_bp=np.sqrt((g.net.clip(upper=0)**2).mean())*1e4,
            beta_days=g.beta_000852.count(),beta=g.beta_000852.mean(),decline_days=len(down),
            decline_log=np.log1p(down.net).sum()))
    np.testing.assert_allclose(sum(r["decline_log"] for r in rows),np.log1p(total.net),atol=1e-12)
    summary = dict(peak=str(peak.date()),trough=str(trough.date()),sessions=len(slump),
        recovery=None if recovery is None else str(recovery.date()),
        underwater=None if recovery is None else book.index.get_loc(recovery)-book.index.get_loc(peak),
        initial=initial,end=book.at[trough,"equity"],fees=fees,fraction_cash=pnl.fraction_cash.sum(),
        returns=total.to_dict(),bridge=bridge,
        beta=slump.filter(like="beta_").mean().to_dict())
    print(summary)
    save(dest/"episode.json",summary)
    daily.to_csv(dest/"daily.csv")
    pd.DataFrame(rows).to_csv(dest/"states.csv",index=False)
    pnl.to_parquet(dest/"pnl.parquet",index=False)


if __name__=="__main__":
    with attempt(PRIOR,"r15_drawdown") as folder:
        run(folder)
