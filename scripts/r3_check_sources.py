"""Independent event-date join and comparison of two local report packages."""
import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from quant.research import digest
from quant.workflow import checked
from scripts import cn_extension, cn_financial, r3_filings


def check_shares():
    filings = r3_filings.load_filings()
    archived = pd.read_parquet(r3_filings.ROOT/"filings.parquet")
    history = cn_financial._share_events(cn_financial.ROOT)
    raw = cn_financial.read_year("shares",2026,root=cn_extension.ROOT)
    recent = raw[raw.SECUCODE.str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)")].copy()
    recent["code"] = recent.SECUCODE.str[:6]
    recent["shares"] = recent.TOTAL_SHARES
    recent["notice_date"] = pd.to_datetime(recent.NOTICE_DATE)
    recent["end_date"] = pd.to_datetime(recent.END_DATE)
    cols = ["code","notice_date","end_date","shares"]
    events = pd.concat([history[cols],recent[cols]],ignore_index=True)
    with duckdb.connect() as db:
        db.register("events",events)
        db.register("earnings",filings)
        matched = db.sql("""
            SELECT e.code,e.report_date,arg_max(s.shares,s.end_date) AS expected
            FROM earnings e LEFT JOIN events s ON e.code=s.code
             AND s.end_date<=e.report_date
             AND CAST(s.notice_date AS DATE)<=greatest(e.notice_date,e.update_date,e.entry_date)
            GROUP BY e.code,e.report_date
        """).df()
    keys = ["code","report_date"]
    expected = filings[keys].merge(matched,how="left",validate="1:1").expected
    pd.testing.assert_frame_equal(archived[keys],filings[keys])
    diff = ~np.isclose(archived.report_shares,expected,equal_nan=True,rtol=0,atol=0)
    np.testing.assert_allclose(filings.report_shares,expected,equal_nan=True,rtol=0,atol=0)
    np.testing.assert_allclose(filings.book,filings.bps*expected,equal_nan=True,rtol=0,atol=0)
    print("Share counts, archived discrepancies, corrected discrepancies",len(filings),diff.sum(),0)
    print("Affected report periods",filings.loc[diff,"report_date"].value_counts().to_dict())
    print("Latest component later than earnings notice",int((filings.available_date>filings.notice_date).sum()))


def compare(a,b):
    def read(folder):
        request = json.loads((folder/"request.json").read_bytes())
        if request["mode"]!="cn_third_report" or request["deploy"] is not False:
            raise ValueError("unexpected report")
        parent = request["parent"]
        result = {}
        for name in json.loads((folder/"complete.json").read_bytes()):
            data = checked(folder,name).read_bytes()
            if name=="source.json":
                for key,value in json.loads(data)["inputs"].items():
                    if digest(Path(key))!=value:
                        raise ValueError(f"source changed: {key}")
                result[name] = json.loads(data.replace(parent.encode(),b"PARENT"))
            elif name=="dashboard.html":
                result[name] = data.replace(parent.encode(),b"PARENT")
            else:
                result[name] = data
        return parent,result
    left,x = read(a)
    right,y = read(b)
    required = {"dashboard.html","source.json","mergers.csv","metrics_2020_2025.csv",
                "industry_daily.csv","round2_original.csv","holding_83m.csv","vintages.csv"}
    if left==right or x!=y or not required<=x.keys():
        raise ValueError("independent reports disagree or missing")
    print("Report files agree after normalizing parent references",len(x))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report",type=Path)
    parser.add_argument("replica",type=Path)
    args = parser.parse_args()
    check_shares()
    compare(args.report,args.replica)
