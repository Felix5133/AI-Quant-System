"""Reproducible local display of predeclared comparisons."""
from pathlib import Path
import argparse
import json
import pandas as pd
from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.cn_report import chart, table, PALETTE
from scripts.cn_relative import BANDS, RULES

NAMES = dict(zip([*RULES,"fresh_original","fresh_buffer"], [
    "原版全池","共同池原规则","原规则＋行业中性","季度增强","季度增强＋行业中性",
    "再放宽留仓","同业抽样","双倍摩擦","本金一千万元","延迟一日","空仓起步 · 原版","空仓起步 · 放宽留仓"]))
PERIODS = {"new":"2026 年 1–9 月","late":"2023–2025","early":"2020–2022","history":"2020–2025"}


def render(source):
    s = pd.read_csv(checked(source,"summary.csv"))
    monthly = pd.read_csv(checked(source,"monthly.csv"),index_col=0,parse_dates=True)
    stats = json.loads(checked(source,"tests.json").read_bytes())
    scope = json.loads(checked(source,"plan.json").read_bytes())
    sample = pd.read_parquet(checked(source,"sample.parquet"))
    body = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>沪深研究 · 季报与行业中性</title>
<style>
body{margin:30px auto;max-width:1160px;padding:0 4%;background:#f4f6f7;color:#172f3d;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif}
header{border-top:5px solid #176961;padding:20px 0}small,footer{color:#506775}h1{margin:8px 0;font-size:clamp(24px,4vw,36px)}
h2{font-size:20px}article{padding:18px;margin:15px 0;background:white;border-radius:12px;border:1px solid #dbe3e6}
button{border:1px solid #cad7d8;background:white;color:#184848;padding:9px 15px;border-radius:7px;margin:0 5px 6px 0;cursor:pointer;font:inherit}
button.active{background:#115751;color:white}.scroll{overflow:auto}table{white-space:nowrap;border-collapse:collapse;font-size:14px;width:100%}
td,th{text-align:right;padding:7px;border-bottom:1px solid #e9eeee;font-variant-numeric:tabular-nums}
td:first-child,th:first-child{text-align:left}th{color:#436368;background:#eff6f5}
tr:nth-child(5),tr:nth-child(6){background:#edf8f4}
svg{max-width:540px;width:100%;font-size:12px;fill:#47606a}span{display:inline-block;margin-right:15px}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));align-items:center;gap:10px}
footer{overflow-wrap:anywhere}summary{cursor:pointer}
</style><header><small>A 股研究　 /　第二轮　 /　只读历史数据　 /　禁止实盘</small>
<h1>季报更新和行业中性化能否改善选股？</h1>
100–200 亿从低波动出发，季度增强加入 20% 盈利质量。200–500 亿沿用四因子，更新盈利质量和估值。
中性组合按共同池各板块的股票数分配权重，再在板块内排序。两档的留仓上限分别由行业席位的 1 倍放宽到 2 倍、2 倍放宽到 3 倍。</header>"""
    for key,label in PERIODS.items():
        body += f'<button class="{"active" if key=="new" else ""}" data-key="{key}">{label}</button>'
    for key,label in PERIODS.items():
        new = key=="new"
        body += f'<section id="{key}" {"" if new else "hidden"}><h2>{label}　·　{"九个月累计收益" if new else "年化复合收益"}</h2>'
        body += "".join(f'<span style="color:{color}">━━ {NAMES[r]}</span>' for r,color in zip(
            ["buffer","original","quarter_neutral","peer"],PALETTE))
        for b in BANDS:
            rows = s[(s.phase==key)&(s.band==b)]
            start,end = scope["phases"][key]
            paths = monthly.loc[start:end,[b+"/"+name for name in ("buffer","original","quarter_neutral","peer")]]
            cols = ["规则","累计收益" if new else "年化收益","最大回撤","区间双边换手","行业偏离"]
            data = [[NAMES[x.rule],f"{(x.net if new else x.annual):.2%}",f"{x.drawdown:.2%}",
                     f"{x.turnover:.2f} 倍",f"{x.filled_gap:.2%}" if pd.notna(x.filled_gap) else "—"]
                    for x in rows.itertuples()]
            body += f'<article><strong>{b} 亿元　·　共同池等权毛收益 {rows.pool.iloc[0]:.2%}</strong><div class="cols">'
            body += chart((1+paths).cumprod()) + table(pd.DataFrame(data,columns=cols)) + "</div></article>"
        if not new:
            t = stats[key]
            values = []
            for name,r in zip(t["names"],t["columns"]):
                b,contrast = name.split("/")
                left,right = contrast.split("-")
                ci = r["bootstrap_mean_ci95"]
                values.append([b, NAMES[left]+" 减 "+NAMES.get(right,"全池毛收益"),
                    f'{t["mean"][name]:.3%}',f"{ci[0]:.3%} 至 {ci[1]:.3%}", f'{r["fdr_by"]:.3f}'])
            body += "<details><summary>14 项配对检验 · 双侧 HAC 与 BY 校正</summary>"+table(
                pd.DataFrame(values,columns=["亿元","比较","月均差","区块抽样 95% 区间","校正 q"]))+"</details>"
        body += "</section>"
    body += f"""<footer>每条曲线按窗口起点净值 1 展示。除空仓起步两项外，组合跨期连续持有。收益已计成本，共同池毛收益除外。双倍摩擦仅翻倍佣金和冲击。
行业偏离为调仓首日收盘股票权重与共同池行业权重之差绝对值之和的一半，按月平均，剔除现金。延迟情景未计算此项。
<br>共同样本 {len(sample):,} 个股票月。季度数据年龄中位 {sample.q_age.median():.0f} 天，原年报 {sample.age.median():.0f} 天。
行业标签存在追溯统一风险。开盘撮合、股息税与停牌为近似处理。新增九个月不年化，不作显著性判断。全部记录仅用于研究。<br>实验 {source.name}</footer>
<script>for(let b of document.querySelectorAll("button"))b.onclick=()=>{{
for(let s of document.querySelectorAll("section"))s.hidden=s.id!==b.dataset.key;
for(let t of document.querySelectorAll("button"))t.classList.toggle("active",b===t)}}</script></html>"""
    return body


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    args=parser.parse_args()
    with attempt(args.source,"cn_round2_report") as root:
        save(root/"source.json",dict(code=digest(Path(__file__)),parent=digest(args.source/"complete.json")))
        (root/"dashboard.html").write_text(render(args.source), encoding="utf8")
