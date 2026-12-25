"""Independent period matching and one latest-valid balance sheet sensitivity."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.r17_book import R3, MARKET, ORIGINAL, score, pct, plans, replay, historical, holdings, load_filings
from scripts.r12_stress import annual_pairs

FIRST = Path("experiments/5b83a095c2904ebfb2d92d02a3ec12ac")
SECOND = Path("experiments/19eaa71845a54a8f996e039530ede25a")


def match(sample, filings):
    if filings.duplicated(["code","report_date"]).any() or not filings.available_date.gt(filings.report_date).all():
        raise ValueError("invalid vintage")
    if not sample.new_report_date_known.lt(sample.date).all():
        raise ValueError("unavailable baseline")
    candidates = sample[["date","code","new_report_date"]].merge(
        filings[["code","report_date","available_date","book"]],on="code")
    candidates = candidates[(candidates.available_date<candidates.date) &
                            (candidates.report_date>candidates.new_report_date)].sort_values("report_date")
    valid = candidates.book.gt(0) & np.isfinite(candidates.book)
    z = sample.copy()
    for label,table in [("single",candidates),("valid",candidates[valid])]:
        cols = ["date","code","report_date","available_date","book"]
        latest = table.drop_duplicates(["date","code"],keep="last")[cols].copy()
        latest.columns = ["date","code",label+"_period",label+"_known",label+"_value"]
        z = z.merge(latest,on=["date","code"],how="left",validate="1:1")
        values = z[label+"_value"]
        use = values.gt(0)&np.isfinite(values)
        z[label] = values.where(use,z.new_book)
        z[label+"_used"] = use
        z[label+"_age"] = (z.date-z[label+"_period"].where(use,z.new_report_date)).dt.days
    return z


def run(dest):
    if digest(FIRST/"complete.json") != digest(SECOND/"complete.json"):
        raise ValueError("replica mismatch")
    for root in (FIRST,SECOND):
        for name in json.loads((root/"complete.json").read_bytes()):
            checked(root,name)
    for p,sha in json.loads(checked(FIRST,"plan.json").read_bytes())["inputs"].items():
        if digest(Path(p))!=sha:
            raise ValueError("changed input "+p)
    files = [FIRST/"complete.json",SECOND/"complete.json",Path("scripts/r17_review.py"),
             Path("docs/SPEC/CN_ROUND17_AUDIT.md"),Path("scripts/r12_stress.py")]
    save(dest/"plan.json",dict(deploy=False,holdout=False,candidates=1,inputs={str(p):digest(p) for p in files}))
    x = pd.read_parquet(checked(R3,"sample.parquet"))
    raw = load_filings()
    stamp = raw[["notice_date","update_date","entry_date","cash_date"]].max(axis=1)
    if not stamp.eq(raw.available_date).all():
        raise ValueError("invalid archive availability")
    lag = raw[raw.report_date.dt.year.between(2019,2024)]
    print("days after period",lag.filter(regex="date$").apply(lambda c:(c-lag.report_date).dt.days.median()).to_dict())
    band = "200-500"
    z = match(x[x.band.eq(band)&(x.date<"2025-12-01")],raw)
    old = pd.read_csv(checked(FIRST,"timing.csv"),parse_dates=["date"],dtype={"code":str},
                      float_precision="round_trip").set_index(["date","code"]).sort_index()
    new = z.set_index(["date","code"]).sort_index()
    pd.testing.assert_index_equal(old.index,new.index)
    for a,b in [("selected","single"),("used","single_used"),("age","single_age")]:
        np.testing.assert_array_equal(old[a],new[b])
    z["prior_age"] = (z.date-z.new_report_date).dt.days
    print("newer, usable, latest valid",z.single_period.count(),z.single_used.sum(),z.valid_used.sum())
    print(z[z.single_used][["prior_age","single_age"]].median().to_dict())
    z.to_parquet(dest/"signals.parquet",index=False)
    baseline = score(z,ORIGINAL[band])
    sc = pd.DataFrame({name:(4*baseline+pct(z,z[field]/z.mv))/5
                       for name,field in [("prior","new_book"),("single","single"),("valid","valid")]})
    family = plans(z,sc)
    panel = pd.read_parquet(checked(MARKET,"market.parquet")).loc[:pd.Timestamp("2025-12-31")]
    rows, annual, changes = [],[],[]
    for name,plan in family.items():
        for day,weights in plan.items():
            original = family["prior"][day]
            for code in sorted(original.keys()|weights.keys()):
                if original.get(code)!=weights.get(code):
                    changes.append((name,day,code,original.get(code,0.),weights.get(code,0.)))
        for cost in (1,2):
            book,orders = replay(panel,plan,cost=cost)
            holdings(panel,book,orders)
            if name!="valid":
                expected = pd.read_parquet(checked(FIRST,f"{name}-{cost}.parquet"))
                pd.testing.assert_frame_equal(book,expected,check_exact=True,check_freq=False)
            else:
                book.to_parquet(dest/f"valid-{cost}.parquet")
                orders.to_parquet(dest/f"orders-{cost}.parquet",index=False)
            base = pd.read_parquet(checked(FIRST,f"prior-{cost}.parquet"))
            annual.append(annual_pairs(base,book).assign(model=name,cost=cost))
            gap = np.log1p(book.returns)-np.log1p(base.returns)
            rows.append(dict(model=name,cost=cost,**historical(book),
                diff_months=sum(g!=family["prior"][d] for d,g in plan.items()),
                aug_sep_log=gap.loc["2022-08":"2022-09"].sum(),total_log=gap.sum()))
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(dest/"summary.csv",index=False)
    pd.concat(annual).to_csv(dest/"annual.csv",index_label="year")
    pd.DataFrame(changes,columns=["model","date","code","prior","weight"]).to_csv(dest/"changes.csv",index=False)


if __name__=="__main__":
    with attempt(FIRST,"r17_review") as dest:
        run(dest)
