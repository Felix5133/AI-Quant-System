"""Isolated five-minute cash redeployment scenarios, never orders."""
from pathlib import Path
import pandas as pd
import numpy as np
from scripts.cn_execution import _fees, _round_lot
from scripts.r3_execution import _allocate, _limits, _reserve
from quant.workflow import attempt, checked
from quant.research import digest, save

SOURCE = Path("experiments/7b05d9fb04e843b09cbdc9eb59635109")
CASES = {"base":(35,.01,1,False),"later":(55,.01,1,False),
         "thin":(35,.005,1,False),"double":(35,.01,2,False),"high":(35,.01,1,True)}


def freeze(group, volume, fraction, cost, budget):
    instructions = []
    date = int(group.date.iloc[0].strftime("%Y%m%d"))
    for r in group.itertuples():
        low,high = _limits({},None,r.code,date,r.pre_close,False)
        qty = _round_lot(r.code,min(r.remainder,r.capacity/high,volume.get(r.code,0)*fraction))
        instructions.append((True,r.code,low,high,qty,"" if qty else "capacity"))
    frozen = list(_allocate(instructions,budget,date,cost))
    if sum(_reserve(q*h,date,cost) for _,_,_,h,q,_ in frozen if q)>budget+1e-6:
        raise ValueError("reservation failed")
    return frozen


def fill(order, bar, fraction, cost, worst, date):
    _,code,low,high,qty,status = order
    if not qty:
        return 0,0.,0.,status
    if bar is None or bar.volume<=0:
        return 0,0.,0.,"missing"
    if bar.high>=high-1e-7 or bar.low<low-1e-7:
        return 0,0.,0.,"limit"
    vwap = bar.amount/bar.volume
    if not bar.low-1e-7<=vwap<=bar.high+1e-7:
        return 0,0.,0.,"invalid_vwap"
    price = bar.high if worst else vwap
    amount = _round_lot(code,min(qty,bar.volume*fraction))
    if not amount:
        return 0,0.,0.,"capacity"
    fee = sum(_fees(amount*price,False,date,cost))
    return amount,price,fee,"filled" if amount==qty else "partial"


def study(pending, bars):
    rows=[]
    for (strategy,day),g in pending.groupby(["strategy","date"]):
        date = int(day.strftime("%Y%m%d"))
        budget=g.budget.iloc[0]
        if g.budget.nunique()!=1 or not 0<budget<np.inf or g.code.duplicated().any():
            raise ValueError("invalid cash or duplicate")
        data=bars[bars.date.eq(day)]
        for case,(minute,rate,cost,worst) in CASES.items():
            decision=day+pd.Timedelta(hours=9,minutes=minute)
            volume=data[data.time.eq(decision)].set_index("code").volume.to_dict()
            frozen=freeze(g,volume,rate,cost,budget)
            end=decision+pd.Timedelta(minutes=10)
            obs={r.code:r for r in data[data.time.eq(end)].itertuples()}
            for order in frozen:
                code=order[1]
                qty,price,fee,status=fill(order,obs.get(code),rate,cost,worst,date)
                rows.append((strategy,day,case,code,decision,end,order[4],qty,price,fee,status))
    result=pd.DataFrame(rows,columns=["strategy","date","case","code","decision","bar_end",
        "submitted","quantity","price","fees","status"])
    x=result.merge(pending,on=["strategy","date","code"],validate="m:1",suffixes=("","_opening"))
    x["spent"]=x.quantity*x.price+x.fees
    x["pnl"]=x.quantity*(x.close-x.price)-x.fees
    if (x.quantity>x.remainder).any() or (x.spent-x.fees>x.capacity+1e-6).any():
        raise ValueError("capacity exceeded")
    daily=x.groupby(["strategy","case","date"]).agg(budget=("budget","first"),equity=("equity","first"),
        spent=("spent","sum"),fees=("fees","sum"),pnl=("pnl","sum"),fills=("quantity",lambda v:v.gt(0).sum()))
    if (daily.spent>daily.budget+1e-6).any():
        raise ValueError("cash exceeded")
    daily["bp"]=daily.pnl/daily.equity*10000
    daily["used"]=daily.spent/daily.budget
    return x,daily


def run(dest):
    from scripts import r5_bars
    files=[SOURCE/"complete.json",Path("docs/SPEC/CN_ROUND5.md"),Path(__file__),
           Path(r5_bars.__file__),Path("scripts/cn_execution.py"),Path("scripts/r3_execution.py")]
    save(dest/"plan.json",dict(inputs={p.as_posix():digest(p) for p in files},cases=CASES,deploy=False))
    pending=pd.read_parquet(checked(SOURCE,"pending.parquet"))
    bars=r5_bars.load_bars().sort_values(["date","code","time"]).reset_index(drop=True)
    if bars.duplicated(["code","time"]).any():
        raise ValueError("duplicate timestamp")
    bars.to_parquet(dest/"bars.parquet",index=False)
    first=bars[bars.time.dt.strftime("%H:%M")=="09:35"]
    pairs=pending.merge(first,on=["date","code"],suffixes=("_daily","_bar"),validate="1:1")
    print("Bars, coverage, opening differences",len(bars),len(pairs),
          (abs(pairs.open_daily-pairs.open_bar)>.005).sum())
    x,daily=study(pending,bars)
    if len(x)!=469*len(CASES) or len(daily)!=22*len(CASES):
        raise ValueError("incomplete paths")
    x.to_csv(dest/"orders.csv",index=False)
    daily.to_csv(dest/"daily.csv")
    summary=daily.groupby(["strategy","case"]).agg(avg_bp=("bp","mean"),median_bp=("bp","median"),
        worst_bp=("bp","min"),best_bp=("bp","max"),positive=("bp",lambda s:s.gt(0).sum()),
        used=("used","mean"),fills=("fills","sum"),fees=("fees","sum"))
    summary.to_csv(dest/"summary.csv")
    print(summary.round(3).to_string())


if __name__=="__main__":
    with attempt(SOURCE,"cn_r5_intraday") as dest:
        run(dest)
