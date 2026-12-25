"""Fixed A-share validation. Local snapshots only, no order routing or searches."""
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

import numpy as np
import pandas as pd

from quant.workflow import attempt, digest, save
from scripts.ashare_indices import load_indices
from scripts.ashare_size import academic, index_panel, inference

BASE = 100000.
START = "2019-01-01"


def rules(bars):
    """Price and volume templates in sessions. Never infer perpetual funding for ETFs."""
    price = bars.adj_close
    prior = price.shift(1)
    volume = bars.volume / bars.split.cumprod()
    indicators = pd.DataFrame({
        "hold": True,
        "momentum": (price.pct_change(12)+price.pct_change(48)) > 0,
        "reversal": (price.pct_change(6)<0) & (volume>volume.rolling(24).mean()),
        "breakout": np.log(price/prior.rolling(24).mean()) > np.log(prior).diff().rolling(24).std()
    },index=bars.index)
    return indicators.iloc[::6].reindex(bars.index,method="ffill").astype(int)


def simulate(bars, signal, start=START, cost=1):
    if (not signal.index.equals(bars.index) or not signal.isin([0,1]).all()
            or not bars.index.is_monotonic_increasing or not bars.index.is_unique
            or cost not in (1,2)):
        raise ValueError("invalid ETF inputs")
    b = bars[["open","close","volume","split","dividend","pay_date"]].copy()
    if (not np.isfinite(b.iloc[:,:5]).all().all() or (b[["open","close","split"]]<=0).any().any()
            or (b.volume<0).any() or (b.dividend<0).any()):
        raise ValueError("invalid prices or events")
    b["target"] = signal.shift(2,fill_value=0)
    b["previous"] = bars.close.shift()
    b["capacity"] = (bars.volume.shift(fill_value=0)*.001).astype(int)*100
    b["decision"] = bars.index.to_series().shift(2)
    cash, shares, pending, records = BASE, 0, [], []
    for row in b.loc[start:].itertuples():
        date = row.Index
        old = shares
        if row.dividend:
            if pd.isna(row.pay_date) or row.pay_date < date:
                raise ValueError("invalid dividend dates")
            pending.append((row.pay_date, old*row.dividend))
        paid = sum(v for d,v in pending if d <= date)
        pending = [(d,v) for d,v in pending if d > date]
        cash += paid
        due = sum(v for _,v in pending)
        shares = int((Decimal(old)*Decimal(str(row.split))).to_integral_value(rounding=ROUND_CEILING))
        ref = (row.previous-row.dividend)/row.split
        delta = 0
        fee = slip = 0.
        if row.target and row.open < ref*1.099:
            lots = min(int(cash/row.open/100),row.capacity//100)
            while lots:
                value = lots*100*row.open
                if value + cost*(max(5.,value*.0003)+lots*100*.001) <= cash:
                    break
                lots -= 1
            delta = lots*100
        elif not row.target and shares and row.open > ref*.901:
            delta = -min(shares,row.capacity)
        if delta:
            fee = cost*max(5.,abs(delta)*row.open*.0003)
            slip = cost*.001*abs(delta)
            cash -= delta*row.open + fee + slip
            shares += delta
        if cash < -1e-7 or shares<0:
            raise ValueError("invalid cash or inventory")
        equity = cash+due+shares*row.close
        records.append(dict(date=date,decision=row.decision,target=row.target,shares=shares,
            delta=delta,open=row.open,close=row.close,cash=cash,dividend_paid=paid,receivable=due,
            fee=fee,slippage=slip,equity=equity))
    ledger = pd.DataFrame(records).set_index("date")
    ledger["returns"] = ledger.equity/ledger.equity.shift(fill_value=BASE)-1
    ledger["drawdown"] = ledger.equity/ledger.equity.cummax().clip(lower=BASE)-1
    # Independently reconstruct wealth changes across distributions and conversions.
    prev = ledger.shares.shift(fill_value=0)
    pnl = ((ledger.shares-ledger.delta)*ledger.close-prev*ledger.close.shift(fill_value=0)
           +prev*bars.dividend.reindex(ledger.index)+ledger.delta*(ledger.close-ledger.open)
           -ledger.fee-ledger.slippage)
    np.testing.assert_allclose(ledger.equity, BASE+pnl.cumsum(),atol=1e-6,rtol=0)
    return ledger


def study():
    from scripts.ashare_etfs import load_etfs
    with attempt(Path("ashare"), "fixed_comparison") as root:
        save(root/"protocol.json",dict(start=START,capital=BASE,frequency=6,
             fee_bp=3,minimum=5,slippage=.001,delay=2,deploy=False,search=False,
             sources={p.name:digest(p) for p in Path("scripts").glob("ashare*.py")}))
        indices = load_indices()
        market, annual, spreads = index_panel(indices)
        market.to_csv(root/"indices.csv")
        annual.to_csv(root/"annual.csv")
        spreads.to_csv(root/"index_spreads.csv")
        factors = academic()
        factors.to_csv(root/"monthly_size.csv")
        tests = []
        for label, panel in (("all",factors),("pre2015",factors.loc[:"2014"]),
                             ("since2015",factors.loc["2015":]),("since2019",factors.loc["2019":]),
                             ("since2021",factors.loc["2021":]),("indices",spreads),
                             ("indices_since2019",spreads.loc["2019":])):
            tests.append(inference(panel).assign(sample=label))
        pd.concat(tests).to_csv(root/"size_tests.csv",index=False)
        summary,excess,windows = [],{},[]
        for symbol, bars in load_etfs().items():
            targets = rules(bars)
            pd.testing.assert_frame_equal(targets.iloc[:-121],rules(bars.iloc[:-121]))
            sessions = indices["000300"].loc[START:].index
            expected = sessions.drop(pd.Timestamp("2022-09-02")) if symbol=="512100" else sessions
            if not expected.equals(bars.loc[START:].index):
                raise ValueError("unexpected ETF session gap")
            for start in ("2017-01-01","2019-01-01","2021-01-01","2023-01-01","2025-01-01"):
                held = simulate(bars,targets.hold,start=start)
                windows.append(dict(start=start,symbol=symbol,net=held.equity.iloc[-1]/BASE-1,
                                    drawdown=held.drawdown.min()))
            for name in targets:
                ledger = simulate(bars,targets[name])
                stress = simulate(bars,targets[name],cost=2)
                key = f"{symbol}-{name}"
                ledger.to_csv(root/f"{key}.csv")
                stress.to_csv(root/f"{key}-stress.csv")
                net = ledger.equity.iloc[-1]/BASE-1
                monthly = ledger.equity.resample("ME").last()
                ret = monthly/monthly.shift(fill_value=BASE)-1
                if name=="hold":
                    hold, passive = net, ret
                    market_returns = ledger.returns
                else:
                    excess[key] = ret-passive
                r = ledger.returns
                beta = r.cov(market_returns)/market_returns.var()
                years = (ledger.index[-1]-ledger.index[0]).days/365.2425
                summary.append(dict(symbol=symbol,rule=name,net=net,excess=net-hold,
                    cagr=(1+net)**(1/years)-1, sharpe=r.mean()/r.std()*np.sqrt(len(r)/years),
                    beta=beta,alpha_daily=r.mean()-beta*market_returns.mean(),
                    stress=stress.equity.iloc[-1]/BASE-1,drawdown=ledger.drawdown.min(),
                    order_count=int(ledger.delta.ne(0).sum()),invested=ledger.shares.gt(0).mean(),
                    friction=(ledger.fee+ledger.slippage).sum(),last_shares=ledger.shares.iloc[-1]))
        pd.DataFrame(summary).to_csv(root/"etfs.csv",index=False)
        pd.DataFrame(windows).to_csv(root/"holding_periods.csv",index=False)
        inference(pd.DataFrame(excess)).to_csv(root/"active_tests.csv",index=False)
        save(root/"inputs.json",{str(p):digest(p) for p in Path("data/ashare").rglob("*") if p.is_file()})
    return root


if __name__=="__main__":
    study()
