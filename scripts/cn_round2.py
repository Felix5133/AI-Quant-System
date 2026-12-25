"""Locked comparison of quarterly information, industry neutrality and retention."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from quant.workflow import attempt, checked
from quant.research import digest, save
from quant.statistics import evaluate
from scripts.cn_execution import replay
from scripts.cn_rebuild import OLD
from scripts.cn_relative import BANDS, RULES, targets
from scripts.cn_study import metrics
from scripts.cn_window import build, exposures, holdings

PHASES = {"early":("2020","2022"),"late":("2023","2025"),"history":("2020","2025"),
          "new":("2026","2026")}
PAIRS = [("quarter","annual"),("annual_neutral","annual"),("quarter_neutral","quarter"),
         ("buffer","quarter_neutral"),("buffer","original"),("buffer","peer"),("buffer","pool")]


def summarize(root,results,orders,bm,exposure):
    summary, tests = [], {}
    month = pd.DataFrame({k:(1+v.returns.iloc[1:]).groupby(
        v.index[1:].to_period("M")).prod()-1 for k,v in results.items()})
    if not month.index.equals(bm.index.to_period("M")):
        raise ValueError("calendar mismatch")
    month.index = bm.index
    month.to_csv(root/"monthly.csv")
    for label,(start,end) in PHASES.items():
        ref = bm.loc[start:end]
        if label!="new":
            matrix = {}
            for b in BANDS:
                for test,base in PAIRS:
                    other = ref[b] if base=="pool" else month[b+"/"+base].loc[start:end]
                    matrix[b+"/"+test+"-"+base] = month[b+"/"+test].loc[start:end]-other
            delta = pd.DataFrame(matrix)
            stat = evaluate(delta.to_numpy())
            stat.update(names=list(delta),mean=delta.mean().to_dict())
            tests[label] = stat
        for key,ledger in results.items():
            b,rule = key.split("/")
            if rule.startswith("fresh") and label!="new":
                continue
            block = ledger.iloc[1:].loc[start:end]
            filled = orders[key].set_index("date").sort_index().loc[start:end]
            row = metrics(block,filled,ref.market)
            gross = (1+ref[b]).prod()
            row["pool"] = gross-1 if label=="new" else gross**(12/len(ref))-1
            if label=="new":
                for name in ("annual","sharpe","sortino","calmar","turnover_year"):
                    row[name] = np.nan
            risk = exposure[(exposure.strategy==key)&exposure["first"].between(block.index[0],block.index[-1])]
            row.update(phase=label,band=b,rule=rule,months=len(ref),
                turnover=block.turnover.sum(),target_gap=risk[risk.stage=="target"].distance.mean(),
                filled_gap=risk[risk.stage=="first_close"].distance.mean())
            summary.append(row)
    save(root/"tests.json",tests)
    df = pd.DataFrame(summary)
    df.to_csv(root/"summary.csv",index=False)
    print(df[df.phase=="new"][["band","rule","net","drawdown","pool","filled_gap"]].round(5).to_string(index=False))


def study(source,root):
    files = [*Path("scripts").glob("cn_*.py"), Path("docs/SPEC/CN_ROUND2.md"),
             source/"complete.json",OLD/"complete.json",*Path("data/ashare").glob("*/manifest.json")]
    save(root/"plan.json",dict(sources={p.as_posix():digest(p) for p in files},
         bands=BANDS,rules=RULES,comparisons=PAIRS,phases=PHASES,max_paths=24,
         deploy=False,locked_holdout=False))
    panel,original,sample,dates,bm = build(source,root)
    print("common",len(sample),flush=True)
    calendar = panel.index.unique("date")
    old = pd.read_parquet(checked(OLD,"daily.parquet"))
    results,orders,choices,exposures_all = {},{},{},[]
    for b in BANDS:
        base = original[original.band==b]
        match = sample[sample.band==b]
        for rule in (*RULES,"fresh_original","fresh_buffer"):
            key = b+"/"+rule
            fresh = rule.startswith("fresh")
            mode = rule.removeprefix("fresh_")
            active = dates[dates>="2025-12"] if fresh else dates
            if rule in ("delay","capacity","stress"):
                plan = choices[b+"/buffer"]
            else:
                group = base if mode=="original" else match
                plan = targets(group[group.date>=active[0]],b,mode,active)
            if rule=="delay":
                plan = {calendar[calendar.get_loc(d)+1]:weights for d,weights in plan.items()}
            choices[key] = plan
            data = panel.loc[active[0]:] if fresh else panel
            capital = 1e7 if mode=="capacity" else 1e6
            ledger,log = replay(data,plan,capital=capital,cost=2 if mode=="stress" else 1)
            if ((log.signal_date>=log.date).any() or (ledger.cash<0).any()
                    or log.duplicated(["date","code"]).any()):
                raise ValueError(key)
            np.testing.assert_allclose(ledger.costs.sum(),log.costs.sum())
            np.testing.assert_allclose(ledger.equity,(1+ledger.returns).cumprod()*capital)
            if rule=="original":
                name = b+("/low_vol" if b==BANDS[0] else "/buffer")
                original_path = old[old.strategy==name].set_index("date").drop(columns="strategy")
                pd.testing.assert_frame_equal(ledger.loc[:"2025"],original_path,check_exact=True,
                                              check_freq=False)
            actual = holdings(data,ledger,log)
            if mode!="delay":
                audit = exposures(key,base,match,plan,actual,ledger)
                if mode not in ("annual","original","quarter") and any(
                        x[-1]>1e-9 for x in audit if x[3]=="target"):
                    raise ValueError("target industry mismatch")
                exposures_all.extend(audit)
            results[key],orders[key] = ledger,log
            print(key,flush=True)
    exp = pd.DataFrame(exposures_all,columns=["strategy","date","first","stage","industries",
                                              "max_abs","distance"])
    exp.to_csv(root/"exposure.csv",index=False)
    pd.DataFrame([(k,d,c,w) for k,days in choices.items() for d,t in days.items() for c,w in t.items()],
        columns=["strategy","date","code","weight"]).to_parquet(root/"targets.parquet",index=False)
    pd.concat(results,names=["strategy"]).reset_index().to_parquet(root/"daily.parquet",index=False)
    pd.concat(orders,names=["strategy"]).reset_index(level=0).to_parquet(root/"orders.parquet",index=False)
    summarize(root,results,orders,bm,exp)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    args = parser.parse_args()
    with attempt(args.source,"cn_round2_fixed") as output:
        study(args.source,output)

