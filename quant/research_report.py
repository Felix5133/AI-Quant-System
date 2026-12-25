"""Verify version decisions and shadow accounting before publishing locally."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_report import spark
from .workflow import attempt, checked


def audit_month(rows, decision, weights, month):
    if (decision["deployable"] is not False or pd.Timestamp(decision["through"]) >=
            pd.Timestamp(month+"-01",tz="UTC") or len(rows)!=8):
        raise ValueError("invalid decision cutoff")
    planned = pd.Series(decision["weights"]).reindex(weights.columns)
    if (planned.isna().any() or (weights<0).any().any() or not np.isfinite(weights).all().all()
            or (weights > planned+1e-10).any().any()):
        raise ValueError("unsafe weights")
    if rows.set_index("candidate").before.to_dict()!=decision["states"]:
        raise ValueError("state mismatch")
    for key, state in decision["states"].items():
        if state in ("retired","suspended") and planned[key]!=0:
            raise ValueError("inactive allocation")


def research_report(parent):
    with attempt(parent,"research_review") as root:
        def read(name):
            return json.loads(checked(parent,name).read_bytes())
        def frame(name):
            return pd.read_csv(checked(parent,name),index_col=0,parse_dates=True)
        log=pd.read_csv(checked(parent,"lifecycle.csv"))
        ledger, weights, returns = map(frame, ["shadow.csv","weights.csv","returns.csv"])
        expected=pd.date_range("2024-05-01","2025-05-01",freq="1h",inclusive="left",tz="UTC")
        if any(not f.index.equals(expected) for f in (ledger,weights,returns)):
            raise ValueError("incomplete replay")
        if read("status.json")["deployed"]!=0 or len(log)!=96:
            raise ValueError("unexpected campaign")
        costs=ledger.allocation_cost
        net=(returns[weights.columns]*weights).sum(axis=1)-costs
        equity=(1+net).cumprod()
        np.testing.assert_allclose(ledger.net,net,atol=1e-12)
        np.testing.assert_allclose(ledger.equity,equity,atol=1e-11,rtol=0)
        np.testing.assert_allclose(ledger.gross,weights.sum(axis=1),atol=1e-10)
        monthly=[]
        for month, rows in log.groupby("month"):
            decision=read(f"decision-{month}.json")
            audit_month(rows,decision,weights.loc[month],month)
            if month==decision["version"]:
                for key,state in decision["states"].items():
                    trial=read(f"trial-{month}-{key}.json")
                    if trial["status"]!=state or trial["spec"]["deployable"] is not False:
                        raise ValueError("version mismatch")
            monthly.append([month,int((rows.weight>0).sum()),int((rows.after=="retired").sum()),
                            f"{ledger.loc[month].gross.mean():.1%}",f"{(1+net.loc[month]).prod()-1:+.2%}"])
        table=pd.DataFrame(monthly,columns=["月份","月初入选","月末已淘汰","平均投入","组合净收益"])
        table.to_csv(root / "monthly.csv",index=False)
        summary=read("shadow.json")
        np.testing.assert_allclose(summary["net"],equity.iloc[-1]-1,atol=1e-11)
        raw=pd.read_csv(checked(parent,"comparison.csv"),index_col=0)
        display=raw[["net","drawdown","hac_p","fdr_by"]].copy()
        for col in ("net","drawdown"):
            display[col]=display[col].map("{:+.2%}".format)
        display.columns=["净收益","最大回撤","HAC p","BY 调整 p"]
        charts=spark("日末净收益",equity.iloc[23::24]-1,".2%","#167662")
        charts+=spark("日内最深回撤",ledger.drawdown.resample("D").min(),".2%","#bc5637")
        html="""<!doctype html><html lang="zh-CN"><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>自动研究审计</title>
<style>body{font:16px/1.65 system-ui;background:#f3f5f3;color:#153536;max-width:1040px;margin:32px auto;padding:0 4%}
section,details{margin:18px 0;background:white;border-radius:14px;padding:20px;overflow:auto}
summary{cursor:pointer;font-weight:650}strong{color:#176957}table{width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:7px;text-align:right;border-bottom:1px solid #eee}td:first-child,th:first-child{text-align:left}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(275px,1fr));gap:24px}svg{width:100%}</style>
<strong>历史研究　/　2024.05 — 2025.04　/　禁止部署</strong><h1>自动筛选与风险审计</h1>"""
        html+=f"""<p>四轮共 32 个版本，{summary['passed_screen']} 个进入观察。所有版本均已到期或淘汰，部署数为零。</p>
<section><h2>研究组合净收益 {summary['net']:+.2%}　最大回撤 {summary['max_drawdown']:.2%}</h2>
<div class=grid>{charts}</div><p>月初确定权重上限，逐小时复核风险。未分配资金计零收益，包含调拨摩擦。全期共 {summary['active_hours']} 个小时有配置。</p></section>
<section><h2>月度观察</h2>{table.to_html(index=False,border=0)}</section>
<details open><summary>全部候选与持有基准 · 仅对照</summary>
<p>每月从空仓开始。对照组保留已被拒绝的候选，以审计选择偏差。统计校正仅覆盖表中序列。</p>
{display.round(4).to_html(border=0)}</details></html>"""
        (root/"dashboard.html").write_text(html,encoding="utf8")
    return root


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("parent",type=Path)
    research_report(parser.parse_args().parent)
