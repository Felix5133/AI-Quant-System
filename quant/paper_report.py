"""Offline HTML for a verified historical station run."""
import argparse
from html import escape
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .history import MONTHS
from .workflow import SYMBOLS, attempt, checked


LABELS = {"hold": "持有", "trend": "趋势 · 市价", "trend_ioc": "趋势 · 限价 IOC"}
KEYS = {f"{s}-{k}": f"{s}　{v}" for s in SYMBOLS for k, v in LABELS.items()}
HOURS = pd.date_range(MONTHS[0]+"-01", periods=11664, freq="1h", tz="UTC")

HEADER = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>模拟交易监控 · 16 个月</title>
<style>
body{margin:32px auto;padding:0 4%;max-width:1180px;background:#edf2f4;color:#183341;
font:15px/1.6 system-ui;font-variant-numeric:tabular-nums}
h1{margin:4px 0;font-size:32px}h2{font-size:20px}p{color:#496372}
section,details{background:white;border:1px solid #d3e2e7;padding:18px;border-radius:12px;margin:12px 0}
summary{cursor:pointer;font-weight:650}strong{color:#006757}summary span{float:right}
.scroll{overflow:auto}table{width:100%;font-size:14px;white-space:nowrap;border-spacing:3px}
td,th{text-align:right;padding:7px;border-bottom:1px solid #e6edef}td:first-child,th:first-child{text-align:left}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:18px}
svg{background:#f5f8fa;width:100%}small{color:#476675}a{color:#155981}
tr:hover td{outline:1px solid #7f989f}
</style><strong>研究回放　 /　2024.01 — 2025.04　 /　UTC</strong>
<h1>模拟交易监控</h1><p>每组独立起始权益 10,000 USDT，连续 11,664 小时。按初始权益的 10% 确定固定数量，
期末持仓按收盘价计值。无实时委托，未获部署许可。</p>"""


def spark(title, series, fmt, color):
    """A missing weekly Sharpe breaks the line instead of implying zero."""
    valid = series.dropna()
    if valid.empty:
        return f"<div>{title} · 无可用区间</div>"
    low, high = min(0., valid.min()), max(0., valid.max())
    scale = 92/max(high-low, 1e-12)
    points, command = [], "M"
    for i, v in enumerate(series):
        if pd.isna(v):
            command = "M"
            continue
        points.append(f"{command}{400*i/max(len(series)-1,1):.1f} {4+(high-v)*scale:.2f}")
        command = "L"
    return (f'<div><p>{title}</p><svg viewBox="0 0 400 104" role="img" aria-label="{title}">'
            f'<path d="M0 {4+high*scale:.2f}h400" stroke="#b0c6ce"/>'
            f'<path d="{" ".join(points)}" stroke="{color}" stroke-width="1.4" fill="none"/></svg>'
            f'<small>最低 {valid.min():{fmt}}　最高 {valid.max():{fmt}}</small></div>')


def detail(parent, key, row):
    ledger = pd.read_csv(checked(parent, key+"-ledger.csv"), index_col=0, parse_dates=True)
    weekly = pd.read_csv(checked(parent, key+"-rolling.csv"), index_col=0, parse_dates=True).iloc[:,0]
    orders = pd.read_csv(checked(parent, key+"-orders.csv"))
    blocked = ledger.risk_state.notna()
    if not ledger.index.equals(HOURS) or not weekly.index.equals(HOURS):
        raise ValueError("timeline mismatch")
    observed = [ledger.equity.iloc[-1]/10000-1, ledger.drawdown.min(), blocked.sum(),
                ledger.transaction_costs.sum(), ledger.funding_cost.sum(),
                orders.filled_qty.ne(0).sum(), orders.status.eq("REJECTED").sum(),
                orders.status.eq("PARTIALLY_FILLED").sum()]
    np.testing.assert_allclose(observed, [row.net, row.drawdown, row.blocked_hours, row.friction,
                                        row.funding, row.fills, row.rejected, row.partial], atol=1e-9)
    curves = (spark("日末累计净收益", ledger.equity.iloc[23::24]/10000-1, ".2%", "#008476")
              + spark("日内最深回撤", ledger.drawdown.resample("D").min(), ".2%", "#bb5832")
              + spark("日末滚动周 Sharpe", weekly.iloc[23::24], ".2f", "#315997"))
    first = str(ledger.index[blocked][0]) if blocked.any() else "无"
    counts = orders.loc[orders.reason.notna(),"reason"].value_counts()
    reasons = "　".join(f"{escape(str(k))} × {n}" for k,n in counts.items()) or "无异常回执"
    return (f'<details id="{key}" {"open" if key=="BTCUSDT-trend" else ""}>'
            f'<summary><span>{row.net:+.2%}</span>{KEYS[key]}</summary>'
            f'<div class="grid">{curves}</div><p>首次锁定 {first}　期末持仓 {row.ending_position:.8f}</p>'
            f'<p>订单 {len(orders)}　部分成交 {row.partial}　撤单 {orders.status.eq("CANCELED").sum()}'
            f'　{reasons}</p></details>')


def render(parent):
    status = json.loads(checked(parent,"status.json").read_bytes())
    if status != dict(continuous_hours=len(HOURS), deploy=False, live=False,
                      mode="historical_benchmarks", passed=6):
        raise ValueError("expected a completed historical rehearsal")
    summary = pd.read_csv(checked(parent,"summary.csv"), index_col=0)
    months = pd.read_csv(checked(parent,"monthly.csv"), index_col=0)
    if list(summary.index)!=list(KEYS) or list(months)!=list(KEYS) or tuple(months.index)!=MONTHS:
        raise ValueError("unexpected research cohort")
    np.testing.assert_allclose((1+months).prod()-1, summary.net, atol=1e-10)
    rows, panels = [], []
    for key, row in summary.iterrows():
        panels.append(detail(parent,key,row))
        rows.append([KEYS[key],f"{row.net:+.2%}",f"{row.drawdown:.2%}",f"{row.friction:.2f}",
                     f"{row.funding:.2f}",int(row.blocked_hours),int(row.fills),int(row.rejected)])
    table = pd.DataFrame(rows, columns=["基准","净收益","最大回撤","交易成本","资金费","锁定小时","成交","拒单"])
    heat = ["<table><tr><th>月份</th>"+"".join(f"<th>{v}</th>" for v in KEYS.values())+"</tr>"]
    for month, values in months.iterrows():
        cells = []
        for v in values:
            color = "13,152,124" if v>=0 else "215,100,48"
            cells.append(f'<td style="background:rgba({color},{min(.48,abs(v)*9):.3f})">{v:.2%}</td>')
        heat.append(f'<tr><td>{month}</td>{"".join(cells)}</tr>')
    return (HEADER+'<section><h2>六组历史基准</h2><div class="scroll">'+table.to_html(index=False,border=0)
            +'</div><p>成本单位 USDT，正资金费表示支出。成交含部分成交。风控锁定限制新增风险，存量头寸可能继续亏损。</p>'
            +'</section><h2>逐日路径与模拟订单</h2><p>点击展开各组。周 Sharpe 使用 168 小时收益，未年化，'
            +'零波动区间留空。各图横轴为完整 16 个月，纵轴独立缩放。</p>'
            +''.join(panels)+'<section><h2>月度净收益</h2><div class="scroll">'+''.join(heat)
            +'</table></div><p>绿色为正，橙色为负，颜色深浅反映幅度。IOC 在模拟开盘时撮合，未成交余量立即撤销。</p></section></html>')


def paper_report(parent):
    with attempt(parent, "paper_report") as root:
        (root / "dashboard.html").write_text(render(parent), encoding="utf8")
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parent",type=Path)
    paper_report(parser.parse_args().parent)
