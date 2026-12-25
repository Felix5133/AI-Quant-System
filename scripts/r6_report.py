"""Local side-by-side comparison and descriptive robustness checks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from quant.research import digest,save
from quant.workflow import attempt,checked
from scripts.cn_report import chart,table
from scripts.cn_execution import _fees
from scripts.r3_report import SWAPS
from scripts.r6_study import ROOT,BANDS,MODELS

LABELS = dict(zip(MODELS, ["原版","A　低波动","B　低波动＋估值","C　B＋质量",
                           "D　B＋增长","E　B＋动量","F　B＋股息率"]))


def annual_diagnostics(monthly):
    yearly = (1+monthly).groupby(monthly.index.year).prod()-1
    history = yearly.loc[2020:2025]
    if len(history)!=6 or len(monthly.loc["2020":"2025"])!=72:
        raise ValueError("incomplete history")
    rows=[]
    for key in history:
        band,_,cost=key.split("/")
        base=band+"/original/"+cost
        for year in history.index:
            ann=(1+history.drop(index=year)).prod()**.2-1
            rows.append(dict(strategy=key,omitted=year,annual=ann[key],difference=ann[key]-ann[base]))
    return yearly,pd.DataFrame(rows)


def merger_estimates(daily,orders):
    panel=pd.read_parquet(checked(ROOT,"market.parquet"),columns=["close","open","tradable","delisted"])
    records=[]
    for r in daily[daily.writeoff.gt(0)].itertuples():
        date=r.date.strftime("%Y-%m-%d")
        if date not in SWAPS:
            if date!="2023-06-30" or not ((orders.strategy==r.strategy)&orders.date.eq(r.date)
                                       &orders.code.eq("601258")&orders.status.eq("halt")).any():
                raise ValueError("unresolved exit")
            records.append((r.strategy,date,"601258",r.writeoff,0.))
            continue
        old,new,ratio,listed=SWAPS[date]
        frozen=panel.xs(old,level="code").loc[:r.date]
        if not frozen.delisted.iloc[-1]:
            raise ValueError("unexpected writeoff")
        price=frozen.loc[frozen.tradable,"close"].iloc[-1]
        n=round(r.writeoff/price)
        np.testing.assert_allclose(n*price,r.writeoff,rtol=0,atol=1e-6)
        quote=panel.loc[(pd.Timestamp(listed),new)]
        if not quote.tradable or not quote.open>0:
            raise ValueError("no listing price")
        gross=(n*ratio//10000)*quote.open
        credit=gross-sum(_fees(gross,True,int(listed.replace("-","")),int(r.strategy[-1])))
        records.append((r.strategy,date,old,r.writeoff,credit))
    return pd.DataFrame(records,columns=["strategy","date","code","writeoff","credit"])


def render(folder,source):
    monthly=pd.read_csv(checked(source,"monthly.csv"),index_col=0,parse_dates=True)
    stats=json.loads(checked(source,"statistics.json").read_bytes())
    tests=dict(zip(stats["names"],stats["columns"]))
    summary=pd.read_csv(checked(source,"summary.csv")).set_index("strategy")
    daily=pd.read_parquet(checked(source,"daily.parquet"))
    orders=pd.read_parquet(checked(source,"orders.parquet"))
    events=merger_estimates(daily,orders)
    events.to_csv(folder/"exits.csv",index=False)
    credit=events.groupby("strategy").credit.sum().reindex(summary.index,fill_value=0)
    summary["with_swaps"]=(1+summary.net+credit/1e6)**(1/6)-1
    annual,leave=annual_diagnostics(monthly)
    annual.T.to_csv(folder/"years.csv")
    leave.to_csv(folder/"leave_year.csv",index=False)
    summary.to_csv(folder/"adjusted.csv")
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>沪深选股｜第六轮因子对照</title>
<style>
body{background:#f3f6f8;color:#15364a;font:15px/1.75 system-ui,'Microsoft YaHei';margin:30px auto;max-width:1180px;padding:0 4%}
header{border-top:5px solid #086d61;padding:15px 0}h1{font-size:clamp(23px,4vw,35px);margin:8px 0}
h2{font-size:19px}button,select{font:inherit;padding:7px 12px;margin:4px;background:white;color:#17364a;cursor:pointer;border:1px solid #b2c7ca;border-radius:6px}
button[aria-pressed=true]{color:white;background:#09655c}article{padding:17px;background:white;margin:13px 0;border:1px solid #d6e4e6;border-radius:12px}
.scroll{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:7px;border-bottom:1px solid #e2e8ed;text-align:right;font-size:14px}td:first-child,th:first-child{text-align:left}
th{background:#eaf2f4}tbody tr:first-child{background:#f3f6f8}tr:hover td{background:#e0f4ef}small,footer{color:#486579;overflow-wrap:anywhere}
svg{width:100%;font-size:13px;fill:#496179}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr));gap:22px;align-items:center}
</style><header>沪深个股　 /　第六轮　 /　扣费回测
<h1>增删因子，组合收益和回撤如何变化？</h1>
每档使用相同股票池、行业配额与成交规则。历史检验覆盖 2020–2025 年，2026 年截至 11 月只展示累计收益。所有月份均已查看。</header>
<button data-band="200-500" aria-pressed="true">200–500 亿元</button>
<button data-band="100-200" aria-pressed="false">100–200 亿元</button>
<label>对比原版 <select>"""
    page+="".join(f'<option value="{k}" {"selected" if k=="C" else ""}>{LABELS[k]}</option>' for k in MODELS[1:])
    page+="</select></label>"
    for b in reversed(BANDS):
        orig=b+"/original/1"
        title="低波动、估值、质量、流动性等权" if b==BANDS[1] else "低波动 80% 与质量 20%"
        page+=f'<section id="{b}" {"" if b==BANDS[1] else "hidden"}><h2>{b} 亿元　·　原版为{title}</h2>'
        rows,years,tests_table=[],[],[]
        for k in MODELS:
            key=b+"/"+k+"/1"
            row=summary.loc[key]
            stressed=summary.loc[key[:-1]+"2"]
            rows.append([LABELS[k],f"{row.annual:.2%}",f"{row.drawdown:.2%}",f"{row.sharpe:.2f}",
                         f"{row.turnover_year:.2f}",f"{stressed.annual:.2%}",f"{row.with_swaps:.2%}",
                         f"{row.ytd:.2%}",f"{row.ytd_dd:.2%}"])
            years.append([LABELS[k],*[f"{v:.2%}" for v in annual[key]]])
            if k=="original":
                continue
            t=tests[b+"/"+k]
            low,high=t["bootstrap_mean_ci95"]
            diff=monthly.loc["2020":"2025",key]-monthly.loc["2020":"2025",orig]
            tests_table.append([LABELS[k],f"{diff.mean():+.3%}",f"{low:.3%} 至 {high:.3%}",
                                f'{t["hac_p"]:.4f}',f'{t["fdr_by"]:.4f}'])
            delta=leave[leave.strategy.eq(key)].difference
            wins=(annual[key].iloc[:6]>annual[orig].iloc[:6]).sum()
            curves=chart((1+monthly[[orig,key]]).cumprod())
            page+=f"""<article data-model="{k}" {"" if k=="C" else "hidden"}><div class="grid">
<div><b style="color:#007562">━━ 原版</b>　<b style="color:#5367ae">━━ {LABELS[k]}</b>{curves}</div>
<div><h2>相对原版年化差 {(row.annual-summary.loc[orig,"annual"])*100:+.2f} 个百分点</h2>
六个完整年份中有 {wins} 年跑赢原版。每次剔除一个完整年度，剩余五年的年化差范围为 {delta.min()*100:+.2f} 至 {delta.max()*100:+.2f} 个百分点。
<br>月收益差的区块抽样 95% 区间为 {low:.3%} 至 {high:.3%}。</div></div></article>"""
        page+="<article><h2>扣费结果</h2>"+table(pd.DataFrame(rows,columns=[
            "组合","历史年化","最大回撤","夏普","年换手倍数","双倍摩擦年化","含换股估算年化","2026 累计","2026 回撤"]))
        page+="<small>前六项指标为 2020–2025 年。双倍摩擦仅放大佣金和冲击。换股估算单列，不计入主结果。B 至 F 均保留低波动、估值。各候选的因子等权。</small></article>"
        page+="<article><h2>年度收益</h2>"+table(pd.DataFrame(years,columns=["组合",*annual.index]))+"</article>"
        page+="<article><h2>与同档原版配对的历史统计检验</h2>"+table(pd.DataFrame(tests_table,
            columns=["组合","月均差","区块抽样 95% 区间","HAC p","BY q"]))+"</article></section>"
    page+=f"""<footer>曲线从 2019 年末 1 元起算。按月调仓，最早次日成交，未复用同一开盘卖款。
增长早期缺失较多，分红记录可能不全。行业快照滞后、历史财报修订与退市归零影响结果。
逐年剔除仅为历史敏感性分析，不重新训练。未通过封存验证，禁止实盘。实验 {source.name}</footer>
<script>const buttons=document.querySelectorAll("button"), select=document.querySelector("select");
for(const b of buttons)b.onclick=()=>{{
for(const t of buttons)t.setAttribute("aria-pressed",t===b);
for(const s of document.querySelectorAll("section"))s.hidden=s.id!==b.dataset.band}};
select.onchange=()=>{{for(const a of document.querySelectorAll("[data-model]"))a.hidden=a.dataset.model!==select.value}};
</script></html>"""
    (folder/"dashboard.html").write_text(page,encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    source=parser.parse_args().source
    with attempt(source,"r6_report") as dest:
        save(dest/"inputs.json",{p.as_posix():digest(p) for p in [source/"complete.json",
             ROOT/"complete.json",Path(__file__),Path("scripts/r3_report.py"),Path("scripts/cn_report.py"),
             Path("scripts/cn_execution.py"),Path("scripts/r6_study.py")]})
        render(dest,source)
