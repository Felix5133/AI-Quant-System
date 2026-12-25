"""Local human-readable audit. Inputs must be the completed repaired experiment."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scripts.cn_selection import BANDS, RULES
from quant.workflow import attempt, checked
from quant.research import digest, save

LABELS = dict(zip(RULES, ["同池抽样","盈利质量","估值","低波动","流动性","四因子等权","换手缓冲","双倍摩擦"]))
METHODS = {"late":"2023–2025 · 后段复核", "early":"2020–2022 · 前段", "all":"2020–2025 · 全期"}
PALETTE = ["#007562","#5367ae","#b66232","#59606a"]


def chart(values):
    top = np.ceil(values.max().max()*5)/5
    bottom = np.floor(values.min().min()*5)/5
    def y(v):
        return 158 - (v-bottom)*140/max(.01,top-bottom)
    svg = '<svg viewBox="0 0 510 184" role="img" aria-label="月末净值">'
    for v in (bottom,1.,top):
        svg += f'<path d="M46 {y(v)}H500" stroke="#d7dfdf"/><text x="4" y="{y(v)+4}">{v:.2f}</text>'
    for label,color in zip(values, PALETTE):
        line = " ".join(f"{46+j*454/len(values):.2f},{y(v):.2f}" for j,v in
                        enumerate([1., *values[label]]))
        svg += f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{line}"/>'
    return svg + f'<text x="46" y="179">{values.index[0]:%Y-%m}</text><text x="442" y="179">{values.index[-1]:%Y-%m}</text></svg>'


def table(data):
    return '<div class="scroll">'+data.to_html(index=False, border=0, escape=True)+'</div>'


def render(source):
    def csv(name):
        return pd.read_csv(checked(source, name+".csv"))
    stats = json.loads(checked(source,"inference.json").read_bytes())
    result = csv("summary")
    gap = csv("gap")
    ic = csv("ic")
    ic["year"] = (pd.to_datetime(ic.date).dt.to_period("M")+1).dt.year
    cap = pd.read_parquet(checked(source, "cap_check.parquet"))
    matched = cap[cap.reference_mv.gt(0)]
    pool = pd.read_parquet(checked(source,"universe.parquet"))
    prices = csv("price_check")
    returns = csv("returns")
    bm = csv("benchmarks")
    for df in [returns,bm]:
        df.index = pd.to_datetime(df.pop(df.columns[0]))
    if not returns.index.equals(bm.index) or len(returns)!=72 or len(result)!=96:
        raise ValueError("incomplete report")
    head = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>沪深个股 · 四档市值复核</title>
<style>
body{max-width:1160px;margin:auto;padding:32px 4%;font:15px/1.7 system-ui,'Microsoft YaHei',sans-serif;color:#192f36;background:#f5f7f6}
h1{font-size:clamp(25px,4vw,39px);line-height:1.32;margin:.35em 0}header{border-top:4px solid #006c61;padding:18px 0}
small,footer{color:#486169}h2{font-size:21px}h3{margin:0}strong{color:#006c61}article,.block{padding:18px;background:white;border:1px solid #dee6e5;border-radius:10px;margin-bottom:14px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:12px}
button{font:inherit;font-weight:bold;cursor:pointer;background:white;border:1px solid #ccd8d6;color:#14343a;padding:9px 16px;border-radius:6px;margin:0 6px 6px 0}
button.on{background:#0c5150;color:white}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid #e8eceb;padding:7px 9px;font-size:14px}
th{color:#496368;background:#f4f8f7}td:first-child,th:first-child{text-align:left}tr:hover{background:#eaf6f3}
svg{width:100%;font-size:12px;fill:#40535b}summary{cursor:pointer;font-weight:bold}footer{overflow-wrap:anywhere}span{margin-right:18px}
</style><header><small>沪深 A 股　 /　历史研究　 /　无实盘　 /　非封存</small><h1>四档市值中的多因子选股</h1>"""
    head += f"""<strong>{pool.code.nunique():,} 只</strong> 曾满足条件，72 次月度决策，32 条预设回放。每条独立以 100 万元起步，前后段持仓连续。收益以人民币计，分段曲线起点归一。<br>
选股及抽样对照均扣除费用。全池等权按月末收盘价计算毛收益，用于观察基准选择影响。每档取前 30 只，缓冲规则保留上一期目标中排名仍在前 60 的股票。</header>"""
    html = head + ''.join(f'<button onclick="show(this)" data-for="{key}" class="{"on" if key=="late" else ""}">{label}</button>'
                          for key,label in METHODS.items())
    for phase in METHODS:
        sample = result[result.phase==phase]
        years = {"late":(2023,2025),"all":(2020,2025),"early":(2020,2022)}[phase]
        ix = returns.index[returns.index.year>=years[0]]
        ix = ix[ix.year<=years[1]]
        html += f'<section id="{phase}" {"" if phase=="late" else "hidden"}><h2>月末净值</h2>'
        html += "".join(f'<span style="color:{c}">━━ {k}</span>' for k,c in zip(
            ["换手缓冲","四因子等权","低波动","全池等权毛收益"],PALETTE))
        html += '<div class="charts">'
        for band in BANDS:
            v = returns.loc[ix, [band+"/"+k for k in ["buffer","equal","low_vol"]]].copy()
            v["pool"] = bm.loc[ix,"pool_"+band]
            html += f"<article><h3>{band} 亿元</h3>{chart((1+v).cumprod())}</article>"
        html += '</div><h2>年化复合收益</h2><div class="block">'
        matrix = sample.pivot(index="band", columns="rule", values="annual").loc[BANDS, RULES]
        matrix.columns = [LABELS[k] for k in RULES]
        matrix["全池毛收益"] = sample.groupby("band").pool.first()
        html += table(matrix.map(lambda x:f"{x:.2%}").rename_axis("市值 / 亿").reset_index())
        html += "<p>双倍摩擦只将缓冲组合的佣金、最低佣金与冲击成本翻倍。抽样对照按固定散列排序选取，可能受单次抽样影响。</p></div>"
        rows = []
        for _, r in sample.iterrows():
            name = r.band+"/"+r.rule
            q = []
            for ref in ["control","pool"]:
                st = stats[phase+"/"+ref]
                if name not in st["names"]:
                    q.append("—")
                    continue
                value = st["columns"][st["names"].index(name)]["fdr_by"]
                q.append("—" if value is None else f"{value:.3f}")
            rows.append([r.band,LABELS[r.rule],f"{r.annual:.2%}",f"{r.drawdown:.2%}",f"{r.sharpe:.2f}",
                f"{r.turnover_year:.2f}",f"{r.fees:,.0f}",f"{r.cash:.1%}",f"{r.beta_300:.2f}", *q])
        detail = pd.DataFrame(rows,columns=["亿元","组合","年化","最大回撤","夏普","年双边换手倍数",
            "成本 / 元","现金","沪深300 β","抽样 q","全池 q"])
        html += '<h2>风险与统计复核</h2><div class="block">'+table(detail[detail["组合"].isin(["四因子等权","换手缓冲","低波动"])])
        html += "<p>两列 q 分别检验相对同档抽样净收益和全池毛收益的月均收益差。各基准分别对 24 项双侧 HAC 检验做 BY 校正。正向差异还需独立样本验证。夏普按日收益估算，零无风险利率。</p><details><summary>展开全部回放</summary>"+table(detail)+"</details></div>"
        d = ic[ic.year.between(*years)]
        im = d.pivot_table(index="band",columns="factor",values="rank_ic").loc[BANDS]
        html += '<h2>月均 Rank IC</h2><div class="block">'+table(im.rename(columns=LABELS).map(lambda x:f"{x:.3f}").rename_axis("亿元").reset_index())
        html += "<p>高分方向与下月收盘对收盘收益的截面秩相关。只用于诊断，未将标签传给选股程序。</p></div></section>"
    html += f"""<footer>年报时点距信号日中位 {pool.age.median():.0f} 天。补入 {len(gap)} 只股票的 {gap.observations.sum():,} 条历史行情。
年末总市值在 {len(matched):,} 条可比记录中分档一致率为 {matched.same_band.mean():.2%}，另有 {len(cap)-len(matched):,} 条不可比。月界开收盘核对 {prices.pairs.sum():,} 条，开盘差异 {prices.open_diff.sum():,} 条，收盘差异 {prices.close_diff.sum():,} 条。
停牌、开盘成交、股息再投、退市回收与冲击成本均有近似。未做行业中性化，无法排除风格风险。
<br>实验 {source.name}　·　仅作历史研究</footer>
<script>function show(b){{document.querySelectorAll('section').forEach(e=>e.hidden=e.id!==b.dataset.for);document.querySelectorAll('button').forEach(e=>e.classList.toggle('on',e===b))}}</script></html>"""
    return html


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    args = parser.parse_args()
    with attempt(args.source,"cn_selection_report") as root:
        save(root/"source.json", {"report":digest(Path(__file__)), "parent":digest(args.source/"complete.json")})
        (root/"dashboard.html").write_text(render(args.source), encoding="utf8")
