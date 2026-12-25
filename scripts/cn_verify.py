"""Read-only test of a complete research run, with a second implementation of as-of joins."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from quant.research import digest
from quant.workflow import checked
from scripts.cn_financial import load_financial, load_shares
from scripts.cn_selection import BANDS, RULES


def validate(root):
    manifest = json.loads((root/"complete.json").read_bytes())
    for name in manifest:
        checked(root,name)
    protocol = json.loads((root/"protocol.json").read_bytes())
    if protocol["deploy"] or protocol["sealed"] or "gap.csv" not in manifest:
        raise ValueError("not a repaired research-only run")
    for name, sha in protocol["sources"].items():
        if digest(Path(name)) != sha:
            raise ValueError(f"changed research input {name}")
    u = pd.read_parquet(root/"universe.parquet")
    t = pd.read_parquet(root/"targets.parquet")
    d = pd.read_parquet(root/"daily.parquet")
    o = pd.read_parquet(root/"orders.parquet")
    if len(d.strategy.unique())!=32 or u.date.nunique()!=72 or u.duplicated(["date","code"]).any():
        raise ValueError("wrong family size")
    if (u.st.any() or not u.tradable.all() or (u.report_date_known>=u.date).any()
            or (u.end_date_known>=u.date).any() or (u.adv<1e7).any()):
        raise ValueError("ineligible signal")
    for band in BANDS:
        lo, hi = map(int, band.split("-"))
        z = u[u.band==band]
        mv = z.close*z.shares
        if not (mv.ge(lo*1e8) & mv.lt(hi*1e8)).all():
            raise ValueError("wrong capitalization bucket")
        for rule in RULES:
            choices = t[t.strategy==band+"/"+rule]
            if (len(choices)!=2160 or choices.duplicated(["date","code"]).any()
                    or not choices.groupby("date").size().eq(30).all()
                    or len(choices.merge(z,on=["date","code"]))!=len(choices)):
                raise ValueError("target outside pool")
    print("eligible universe and target rows",len(u),len(t))
    reports = load_financial(all_reports=True)
    shares = load_shares()
    latest = pd.to_datetime(dict(year=reports.report_date.dt.year+2,month=5,day=1))
    supplement = 0
    for day, sample in u.groupby("date"):
        a = reports[(reports.available_date<day) & (latest<day)]
        b = shares[(shares.end_date<day) & (shares.notice_date<day)]
        for archive, columns in [(a, ["report_date","profit","roe","ocfps","eps","bps"]),
                                 (b, ["end_date","shares"])]:
            known = archive.sort_values(columns[0]).drop_duplicates("code",keep="last")
            found = known.set_index("code").loc[sample.code]
            pd.testing.assert_frame_equal(found[columns].reset_index(drop=True),
                sample[columns].reset_index(drop=True),check_exact=True,check_dtype=False)
            if columns[0]=="report_date":
                supplement += found.source.eq("f10").sum()
    print("strictly dated statements and shares match, F10 rows", supplement)
    filled = o[o.quantity>0].copy()
    if ((o.signal_date>=o.date).any() or o.duplicated(["strategy","date","code"]).any()
            or (d.cash<0).any() or (d.equity<d.cash).any()):
        raise ValueError("invalid execution")
    gross = filled.quantity*filled.price
    multiplier = np.where(filled.strategy.str.endswith("/stress"),2.,1.)
    tax = np.where(filled.date<"2023-08-28",.001,.0005) * filled.side.eq("sell")
    transfer = np.where(filled.date<"2022-04-29",.00002,.00001)
    charges = (np.maximum(5.,gross*.0003)+gross*.0005)*multiplier + gross*(tax+transfer)
    np.testing.assert_allclose(filled.costs,charges)
    daily = d.set_index(["strategy","date"])
    costs = filled.groupby(["strategy","date"]).costs.sum().reindex(daily.index,fill_value=0.)
    np.testing.assert_allclose(costs,daily.costs)
    for key, group in d.groupby("strategy"):
        wealth = group.equity.to_numpy()/1e6
        np.testing.assert_allclose(group.drawdown,wealth/np.maximum.accumulate(wealth)-1,atol=1e-12)
    print("fills, fees and daily accounts",len(filled),len(d))
    print("writeoffs by date",d[d.writeoff>0].groupby("date").writeoff.count().to_dict())
    result = pd.read_csv(root/"summary.csv")
    print("time split",len(result),"rows")
    for item in result.itertuples():
        start, end = protocol["periods"][item.phase]
        ledger = d[d.strategy==item.band+"/"+item.rule].set_index("date").equity
        prior = ledger[ledger.index < pd.Timestamp(start+"-01-01")].iloc[-1]
        net = ledger.loc[start:end].iloc[-1] / prior - 1
        np.testing.assert_allclose(net,item.net,atol=1e-12)
    print("PASS",root.name)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("--replica",type=Path)
    args = parser.parse_args()
    validate(args.source)
    if args.replica:
        files = json.loads((args.source/"complete.json").read_bytes())
        if files != json.loads((args.replica/"complete.json").read_bytes()):
            raise ValueError("different output fingerprints")
        for name in files:
            checked(args.replica,name)
        print("identical files",len(files),args.replica.name)

