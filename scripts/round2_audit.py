"""Independent checks for the two fixed A-share comparisons. No trading connectivity."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant.research import digest
from quant.workflow import checked
from scripts.cn_quarter import load_quarter, load_seed
from scripts.cn_industry import load_industry


def verify(run, replica):
    manifest = json.loads((run/"complete.json").read_bytes())
    if run.resolve()==replica.resolve() or manifest != json.loads((replica/"complete.json").read_bytes()):
        raise ValueError("two independent reproductions required")
    for name in manifest:
        checked(run,name)
        checked(replica,name)
    plan = json.loads((run/"plan.json").read_bytes())
    if plan["deploy"] or plan["locked_holdout"]:
        raise ValueError("unexpected permission")
    for path,sha in plan["sources"].items():
        if digest(Path(path))!=sha:
            raise ValueError(f"changed input {path}")
    print("Identical outputs",len(manifest),run.name,replica.name)
    u = pd.read_parquet(run/"sample.parquet")
    history = load_industry().set_index(["code","available_date"])
    industry = history.loc[pd.MultiIndex.from_arrays([u.code,u.classified])]
    np.testing.assert_array_equal(industry.industry.to_numpy(),u.industry.to_numpy())
    if ((u.classified>=u.date).any() or (u.period_end_known>=u.date).any()
            or (u.end_date_known>=u.date).any() or (u.report_date_known>=u.date).any()):
        raise ValueError("late record")
    # Independently look up each cash flow by fiscal period, not by row position.
    filings = pd.concat([load_seed(),load_quarter()]).set_index(["code","report_date"])
    def read(data,dates):
        q = filings.loc[pd.MultiIndex.from_arrays([data.code,dates])].reset_index()
        period = q.report_date
        wait = pd.to_datetime((period.dt.year+1+period.dt.is_year_end.astype(int)).astype(str)+
            period.dt.month.map({3:"-04-30",6:"-08-31",9:"-10-31",12:"-05-01"}))
        usable = pd.concat([q.available_date,wait],axis=1).max(axis=1)
        if (usable.to_numpy()>=data.date.to_numpy()).any():
            raise ValueError("premature component")
        return np.column_stack([q.profit,q.report_shares*q.ocfps,q.report_shares*q.bps])
    amount = read(u,u.period_end)
    active = ~u.period_end.dt.is_year_end
    current = u[active]
    amount[active,:2] += (read(current,current.period_end-pd.offsets.YearEnd())[:,:2]-
                          read(current,current.period_end-pd.DateOffset(years=1))[:,:2])
    np.testing.assert_allclose(amount,u[["q_profit","q_cash","q_book"]],rtol=1e-10,atol=.01)
    print("Quarterly components and classifications",len(u),u.code.nunique(),u.date.nunique())
    d = pd.read_parquet(run/"daily.parquet")
    orders = pd.read_parquet(run/"orders.parquet")
    if len(d.strategy.unique())!=24 or (orders.date<=orders.signal_date).any():
        raise ValueError("unexpected strategy count or fill timing")
    fills = orders[orders.quantity>0]
    px = fills.price*fills.quantity
    costs = np.maximum(5.,px*.0003)+px*.0005
    costs *= np.where(fills.strategy.str.endswith("/stress"),2.,1.)
    costs += px*(np.where(fills.date<"2022-04-29",.00002,.00001)+
                 np.where(fills.date<"2023-08-28",.001,.0005)*fills.side.eq("sell"))
    np.testing.assert_allclose(costs,fills.costs)
    summary = pd.read_csv(run/"summary.csv")
    for row in summary.itertuples():
        ledger = d[d.strategy==row.band+"/"+row.rule].set_index("date")
        a,b = plan["phases"][row.phase]
        before = ledger[ledger.index<pd.Timestamp(a+"-01-01")].equity.iloc[-1]
        values = ledger.loc[a:b].equity
        np.testing.assert_allclose(values.iloc[-1]/before-1,row.net,atol=1e-12)
        np.testing.assert_allclose((values/values.cummax().clip(lower=before)-1).min(),
                                   row.drawdown,atol=1e-12)
    print("Fills, daily ledgers, summary rows",len(fills),len(d),len(summary))
    print("PASS")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("replica",type=Path)
    args = parser.parse_args()
    verify(args.run,args.replica)
