"""Offline diagnostics and an unrelated synthetic order rehearsal. No order routing."""
import argparse
from html import escape
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load, snapshot_path
from .factors import forward
from .portfolio import METHODS
from .risk import PaperBook
from .signals import features
from .workflow import SYMBOLS, attempt, checked, digest, matrix


def rehearsal():
    book = PaperBook(10000)
    rows = []

    def log(order, expected):
        if order.status != expected:
            raise ValueError("unexpected simulated order state")
        rows.append(dict(source="synthetic", key=order.key, status=order.status,
                         reason=order.reason, filled=float(order.filled), equity=book.equity))

    log(book.submit("a", "TEST", 10, 100), "NEW")
    log(book.fill("a", "fill1", 4, 100), "PARTIALLY_FILLED")
    book.disconnect()
    log(book.cancel("a"), "CANCELED")
    log(book.submit("b", "TEST", 1, 100), "REJECTED")
    if not book.reconcile({"TEST":4}):
        raise ValueError("simulated account mismatch")
    log(book.submit("c", "TEST", -4, 100, True), "NEW")
    log(book.fill("c", "fill2", 4, 100), "FILLED")
    book.halt()
    log(book.submit("d", "TEST", 1, 100), "REJECTED")
    return pd.DataFrame(rows)


def drift(search):
    fingerprints = json.loads(checked(search, "snapshots.json").read_bytes())
    rows = []
    for symbol in SYMBOLS:
        parts = []
        for month in ("2025-03","2025-04"):
            args = symbol, "1h", month
            parts.append(load(*args))
            if digest(snapshot_path(*args)) != fingerprints[f"{symbol}-{month}"]:
                raise ValueError("market input changed")
        frame = features(pd.concat(parts))
        y = [forward(part, 1) for part in parts]
        for name, x in frame.items():
            march, april = x.loc["2025-03"], x.loc["2025-04"]
            rows.append(dict(symbol=symbol, factor=name,
                             mean_shift_sd=(april.mean()-march.mean())/march.std(),
                             march_ic=march.corr(y[0]), april_ic=april.corr(y[1])))
    return pd.DataFrame(rows)


def chart(title, *lines):
    lo, hi = min(x.min() for x in lines), max(x.max() for x in lines)
    paths = []
    for series, color in zip(lines, ["#087865","#ad6e34"]):
        points = " ".join(f"{i*960/(len(series)-1):.1f},{125-120*(v-lo)/max(hi-lo,1e-12):.2f}"
                          for i,v in enumerate(series))
        paths.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
    return (f'<p>{title}　范围 {lo:.2%} 至 {hi:.2%}</p>'
            f'<svg viewBox="0 0 960 132" role="img" aria-label="{title}">{"".join(paths)}</svg>')


def monitor(parent):
    with attempt(parent, "monitor") as root:
        req = json.loads((parent / "request.json").read_bytes())
        key = req["parent"]
        if req["mode"] != "portfolio" or len(key)!=32 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("invalid parent")
        search = parent.parent / key
        panel = matrix(search, "2025-03-01", 26).loc["2025-04"]
        result = matrix(parent, "2025-04-01", 9)
        diagnostics = drift(search)
        diagnostics.to_csv(root / "drift.csv", index=False)
        rehearsal().to_csv(root / "synthetic-orders.csv", index=False)
        base = (1+result.equal).cumprod()-1
        stats = pd.read_csv(checked(parent,"comparison.csv"),index_col=0)
        rows, details = [], []
        for name in METHODS:
            risk = pd.read_csv(checked(parent, name+"-risk.csv"), index_col=0, parse_dates=True)
            weights = pd.read_csv(checked(parent, name+"-weights.csv"), index_col=0, parse_dates=True)
            if not weights.index.equals(panel.index) or not weights.columns.equals(panel.columns):
                raise ValueError("unaligned weights")
            net = (panel*weights).sum(axis=1)-risk.allocation_cost
            np.testing.assert_allclose(net, result[name], atol=1e-12, rtol=0)
            np.testing.assert_allclose(weights.sum(axis=1),risk.gross,atol=1e-12)
            np.testing.assert_allclose((1+net).cumprod(),risk.equity,atol=1e-12,rtol=0)
            info = json.loads(checked(parent,name+".json").read_bytes())["attribution"]
            rolling = net.rolling(168)
            sharpe = rolling.mean()/rolling.std().replace(0,np.nan)*np.sqrt(168)
            pd.DataFrame(dict(net=net, rolling_week_sharpe=sharpe)).to_csv(root / (name+".csv"))
            rows.append([name, f"{risk.equity.iloc[-1]-1:.2%}", f"{risk.drawdown.min():.2%}",
                         f"{risk.gross.mean():.1%}",f"{risk.cvar.max():.2%}",
                         f"{risk.allocation_cost.sum()*10000:.2f}",
                         f"{stats.loc[name,'dsr']:.3f}",f"{stats.loc[name,'fdr_by']:.3f}"])
            details.append(f'<details {"open" if name=="equal" else ""}><summary>{escape(name)}</summary>'
                +chart("累计收益 · 绿色为本组合，棕色为等权",risk.equity-1,base)
                +chart("回撤",risk.drawdown)+chart("策略资金占比",risk.gross)
                +f'<p>BTC β {info["betas"]["BTCUSDT"]:.3f}　 ETH β {info["betas"]["ETHUSDT"]:.3f}　'
                +f'四因子 R² {info["r_squared"]:.3f}　空仓 {(risk.gross==0).sum()} 小时</p></details>')
        table = pd.DataFrame(rows,columns=["组合","净收益","最大回撤","平均投入","最差小时 CVaR 估计",
                                           "调拨成本 bp","DSR","BY 调整 p"])
        html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>组合回放 · 2025 年 4 月</title><style>
body{background:#f4f5f0;color:#193531;font:16px/1.65 system-ui;margin:3% auto;padding:0 4%;max-width:1100px}
h1{letter-spacing:.02em;margin:8px 0}strong{color:#087865}section,details{padding:20px 24px;
background:white;border-radius:12px;margin:14px 0;overflow:auto}table{width:100%;font-size:14px;
font-variant-numeric:tabular-nums;border-collapse:collapse}td,th{padding:8px;text-align:right;
white-space:nowrap;border-bottom:1px solid #dde5e1}td:first-child,th:first-child{text-align:left}
summary{cursor:pointer;font-weight:650}svg{width:100%;background:#f5f8f6}p{color:#49615d}
</style><strong>离线研究　 /　2025.04　 /　UTC</strong><h1>组合回放与风险监控</h1>
<p>720 小时 · 26 条研究收益序列 · 未封存 · 禁止部署。订单演练仅使用合成数据。</p>
<section><h2>九种资金分配方法</h2>""" + table.to_html(index=False,border=0) + """
<p>净收益已含策略交易摩擦、资金费和调拨成本。投入为策略资金比例，不代表合约名义杠杆。
DSR 和调整 p 值只覆盖本表。单月结果不足以证明策略有效。</p></section>
<h2>逐小时路径</h2><p>展开组合查看 4 月 1 日至 30 日的变化。各图按自身范围缩放。</p>""" + "".join(details)
        html += ('<section><h2>基础因子变化</h2><p>均值偏移按 3 月标准差计。IC 为一小时毛收益相关。</p>'
                 +diagnostics.round(4).rename(columns=dict(symbol="标的",factor="因子",mean_shift_sd="均值偏移",
                 march_ic="3 月 IC",april_ic="4 月 IC")).to_html(index=False,border=0)+'</section></html>')
        (root / "dashboard.html").write_text(html,encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parent",type=Path)
    monitor(parser.parse_args().parent)
