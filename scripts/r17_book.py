"""Standalone balance sheet timing sensitivity, same archived availability rules."""
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.cn_selection import attach
from scripts.r3_filings import load_filings
from scripts.r6_study import pct, plans
from scripts.r7_prune import R3, MARKET, ORIGINAL, score, replay, historical, holdings

SOURCE = Path("experiments/5ceeb7b2f96c4f698856465255924e3d")


def refresh(x, filings):
    z = attach(x,filings,"report_date",["book"])
    if not z.new_report_date_known.lt(z.date).all():
        raise ValueError("late baseline")
    newer = z.report_date.gt(z.new_report_date)
    use = newer & z.book.gt(0) & np.isfinite(z.book)
    z["used"] = use
    z["selected"] = z.new_book.where(~use,z.book)
    z["age"] = (z.date-z.new_report_date.where(~use,z.report_date)).dt.days
    return z


def run(dest):
    paths = [p/"complete.json" for p in (SOURCE,R3,MARKET)]
    paths += [Path(p) for p in ("scripts/r17_book.py","scripts/cn_selection.py","scripts/r3_filings.py",
        "scripts/r3_execution.py","scripts/r6_study.py","scripts/r7_prune.py",
        "docs/SPEC/CN_ROUND17.md","data/ashare/r3_filings/manifest.json")]
    save(dest/"plan.json",dict(inputs={str(p):digest(p) for p in paths},deploy=False,holdout=False))
    band = "200-500"
    sample = pd.read_parquet(checked(R3,"sample.parquet"))
    filings = load_filings()
    dates = filings[["notice_date","update_date","entry_date","cash_date"]].max(axis=1)
    if not filings.available_date.eq(dates).all():
        raise ValueError("unexpected availability")
    z = refresh(sample[sample.band.eq(band)&(sample.date<"2025-12-01")],filings)
    base = score(z,ORIGINAL[band])
    scores = pd.DataFrame({k:(4*base+pct(z,z[field]/z.mv))/5
                           for k,field in [("prior","new_book"),("single","selected")]})
    prior, single = plans(z,scores).values()
    if len(prior)!=72:
        raise ValueError("incomplete calendar")
    changes = sum(prior[d]!=single[d] for d in prior)
    panel = pd.read_parquet(checked(MARKET,"market.parquet")).loc[:pd.Timestamp("2025-12-31")]
    ref = pd.read_parquet(checked(SOURCE,"daily.parquet"))
    print("rows, newer, used, median age, changed months",len(z),z.report_date.gt(z.new_report_date).sum(),
          z.used.sum(),z.age.median(),changes)
    z[["date","code","new_report_date","report_date","report_date_known","used","selected","age"]].to_csv(
        dest/"timing.csv",index=False)
    rows = []
    for cost in (1,2):
        for label,plan in [("prior",prior),("single",single)]:
            book,orders = replay(panel,plan,cost=cost)
            holdings(panel,book,orders)
            if label=="prior":
                expected = ref[ref.strategy.eq(f"{band}/book_price/{cost}")].loc[:"2025"]
                pd.testing.assert_frame_equal(book,expected[book.columns],check_exact=True,check_freq=False)
            book.to_parquet(dest/f"{label}-{cost}.parquet")
            rows.append(dict(cost=cost,model=label,**historical(book)))
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(dest/"summary.csv",index=False)


if __name__=="__main__":
    with attempt(SOURCE,"r17_book") as folder:
        run(folder)
