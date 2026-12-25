"""Verify both attribution packages and render an offline comparison."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from quant.workflow import attempt, checked
from quant.research import digest, save
from scripts.r4_attribution import PERIODS, RUN
from scripts.cn_report import chart, table


def verify(first, second):
    a,b = [json.loads((p/"complete.json").read_bytes()) for p in (first,second)]
    if a!=b or first.resolve()==second.resolve():
        raise ValueError("different packages or identical directory")
    for folder in (first,second):
        request = json.loads((folder/"request.json").read_bytes())
        if (request["parent"]!=RUN.name or request["mode"]!="cn_r4_attribution"
                or request["deploy"] or request["id"]!=folder.name):
            raise ValueError("invalid parent or request")
        for file in a:
            checked(folder,file)
    s = pd.read_csv(first/"summary.csv")
    m = pd.read_csv(first/"monthly.csv",parse_dates=["month"])
    frozen = pd.read_csv(checked(RUN,"monthly.csv"),index_col=0,parse_dates=True)
    if len(m)!=332 or len(s)!=16 or s.duplicated(["strategy","phase"]).any():
        raise ValueError("incomplete result")
    for row in s.itertuples():
        start,end = PERIODS[row.phase]
        returns = frozen.loc[start:end,row.strategy]
        pool = frozen.loc[start:end,row.strategy.split("/")[0]+"/pool"]
        path = m[m.strategy==row.strategy].set_index("month").loc[start:end]
        if not path.index.equals(returns.index):
            raise ValueError("date mismatch")
        np.testing.assert_allclose(path.net,returns,atol=1e-12)
        np.testing.assert_allclose(path.benchmark,pool,atol=1e-12)
        net,base = (1+returns).prod()-1,(1+pool).prod()-1
        np.testing.assert_allclose([row.net,row.benchmark,row.excess,
            row.selection+row.allocation+row.implementation+row.cost,row.day1+row.day2+row.later],
            [net,base,net-base,net-base,row.implementation],atol=1e-12,rtol=0)
    print("Matched files, monthly ledgers, linked periods",len(a),len(m),len(s))
    return s,m


def render(s,m):
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>沪深选股 · 收益归因</title>
<style>body{max-width:1050px;margin:32px auto;padding:0 4%;font:15px/1.75 system-ui,"Microsoft YaHei";background:#f3f6f7;color:#17364a}
h1{font-size:clamp(23px,4vw,34px);margin:8px 0}h2{font-size:18px}header{border-top:5px solid #09776a;padding:15px 0}
article{margin:14px 0;padding:16px;background:white;border:1px solid #dce6e6;border-radius:12px}
button{padding:9px;margin:3px;border-radius:7px;border:1px solid #aabdc8;color:#174559;background:white;cursor:pointer;font:inherit}
button[aria-pressed=true]{background:#09675b;color:white}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid #e1ebee;text-align:right;font-size:14px;padding:6px}td:first-child,th:first-child{text-align:left}
th{background:#edf4f4}tr:hover{background:#e6f6f0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:16px}
svg{width:100%;font-size:13px;fill:#436077}footer,small{color:#496477}</style>
<header>沪深选股研究　 /　第四轮　 /　离线归因
<h1>组合输赢来自选股，还是交易过程？</h1>
比较第三轮固定持仓与同档共同池等权毛收益。2026 年截至 11 月，所有月份均已查看。下表不年化。</header>"""
    names = ["100–200 亿基础","100–200 亿缓冲","200–500 亿基础","200–500 亿缓冲"]
    for i,name in enumerate(names):
        page += f'<button data-id="s{i}" aria-pressed="{str(i==0).lower()}">{name}</button>'
    for i,key in enumerate([b+"/"+r for b in ("100-200","200-500") for r in ("timely","retain")]):
        frame = m[m.strategy==key].set_index("month").loc["2026"]
        block = s[s.strategy==key].set_index("phase")
        y = block.loc["ytd"]
        label = ["1–9 月","10–11 月","1–11 月"]
        rows = [[l,f"{r.net:.2%}",f"{r.benchmark:.2%}",*[f"{v*100:+.2f}" for v in
                 [r.excess,r.selection,r.implementation,r.cost]]]
                for l,r in zip(label,block.loc[["seen","new","ytd"]].itertuples())]
        page += f"""<section id="s{i}" {"" if not i else "hidden"}><article>
<h2>{names[i]}　·　净收益 {y.net:.2%}　·　相对差 {100*y.excess:+.2f} 个百分点</h2>
<div class="grid"><div><b style="color:#007562">━━ 策略净值</b>　<b style="color:#5367ae">━━ 同档共同池</b>
{chart((1+frame[["net","benchmark"]]).cumprod())}</div><div>
<h2>交易过程分解</h2>每月首个交易日贡献 {y.day1*100:+.2f}，第二日 {y.day2*100:+.2f}，其余日期共 {y.later*100:+.2f} 个百分点。包含隔夜跳空、现金和成交约束，不能全部归为滑点。
<h2>另一个视角</h2>过去 36 个月滚动估计的平均 Beta 为 {y.beta:.2f}，市场敏感度差异贡献 {y.beta_effect*100:+.2f}，剩余 {y.residual*100:+.2f} 个百分点。与选股分解有重叠。</div></div>"""
        page += table(pd.DataFrame(rows,columns=["窗口","净收益","共同池","相对差","行业内选股","实现差异","费用"]))
        page += """<small>最后四列为百分点，后三项之和等于相对差，尾差来自四舍五入。行业配置按目标权重计算为零。</small></article>
<article><h2>逐月核对 · 收益率与贡献</h2>"""
        detail = frame[["net","benchmark","selection","implementation","cost","day1","day2","later"]].copy()
        detail.columns = ["组合","共同池","选股","实现差异","费用","其中首日","第二日","其余日"]
        detail = detail.map(lambda v:f"{v:+.2%}")
        detail.insert(0,"月份",frame.index.strftime("%m"))
        page += table(detail)+"</article></section>"
    return page+"""<footer>月末收盘目标作为归因参照，最早次日模拟成交。分期贡献按复利链接。
财报档案存在修订偏差，行业分类可能滞后。结果未通过独立封存验证，禁止实盘。</footer>
<script>for (const b of document.querySelectorAll('button')) b.onclick=()=>{
for(const s of document.querySelectorAll('section'))s.hidden=s.id!==b.dataset.id;
for(const a of document.querySelectorAll('button'))a.setAttribute('aria-pressed',a===b)}</script></html>"""


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("first",type=Path)
    parser.add_argument("second",type=Path)
    args = parser.parse_args()
    with attempt(args.first,"cn_r4_report") as dest:
        data = verify(args.first,args.second)
        save(dest/"source.json",dict(replica=args.second.name,source=digest(args.first/"complete.json"),
             code=digest(Path(__file__)),charts=digest(Path("scripts/cn_report.py"))))
        (dest/"dashboard.html").write_text(render(*data),encoding="utf8")
