"""Read a completed A-share study, verify its files and render a local report."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from quant.workflow import attempt, checked

NAMES = {"510300":"沪深 300", "510500":"中证 500", "512100":"中证 1000"}
RULES = {"hold":"买入持有","momentum":"多尺度动量","reversal":"放量反转","breakout":"波动突破"}


def table(df):
    return '<div class="scroll">'+df.to_html(index=False,border=0)+'</div>'


def render(parent):
    def read(file):
        return pd.read_csv(checked(parent,file+".csv"),dtype={"symbol":str})
    windows=read("holding_periods").pivot(index="start",columns="symbol",values="net")
    active=read("etfs")
    stats=read("size_tests")
    alpha=read("active_tests").set_index("spread")
    curves={}
    for sym in NAMES:
        ledger=read(sym+"-hold")
        final=active[(active.symbol==sym)&(active.rule=="hold")].net.item()
        np.testing.assert_allclose(ledger.equity.iloc[-1]/100000-1, final)
        np.testing.assert_allclose(windows.loc["2019-01-01",sym],final)
        curves[sym]=pd.Series(ledger.equity.values/100000-1,index=pd.to_datetime(ledger.date))
    paths=pd.DataFrame(curves).ffill()
    lo,hi=paths.min().min(),paths.max().max()
    def y(value):
        return 265-240*(value-lo)/(hi-lo)
    svg=['<svg viewBox="0 0 960 315" role="img" aria-label="三只 ETF 逐日累计净收益">']
    for v in np.arange(np.ceil(lo*4),hi*4+1e-6)/4:
        svg.append(f'<path d="M64 {y(v)}H940" stroke="#d4ddd8"/><text x="3" y="{y(v)+5}">{v:.0%}</text>')
    for year in range(2019,2027):
        x=64+876*paths.index.searchsorted(str(year)+"-01-01")/(len(paths)-1)
        svg.append(f'<text x="{x}" y="295">{year}</text>')
    keys=[]
    for sym,color in zip(NAMES,["#3b5a9a","#00856c","#c55b24"]):
        points=" ".join(f"{64+876*i/(len(paths)-1):.1f},{y(value):.1f}" for i,value in enumerate(paths[sym]))
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.7"/>')
        keys.append(f'<b style="color:{color}">{NAMES[sym]}　{paths[sym].iloc[-1]:+.2%}</b>')
    svg.append("</svg>")
    periods=windows.map(lambda x:f"{x:+.2%}").rename(columns=NAMES)
    periods.index=periods.index.str[:4]
    periods.index.name="起始年"
    effects=[]
    for tag, label in [("all","2000.01"),("since2015","2015.01"),("since2019","2019.01")]:
        r=stats[(stats.spread=="SMB")&(stats["sample"]==tag)].iloc[0]
        effects.append([label,int(r.months),f"{r.mean_monthly:+.3%}",f"{r.positive_share:.1%}",
                        f"{r.ci_lower:+.3%} 至 {r.ci_upper:+.3%}",f"{r.hac_p:.4f}"])
    premiums=table(pd.DataFrame(effects,columns=["起点","月数","月均 SMB","正收益月","均值 95% 区间","HAC p"]))
    cards=[]
    for sym,group in active.groupby("symbol"):
        rows=[]
        for r in group.itertuples():
            p="—" if r.rule=="hold" else f"{alpha.loc[sym+'-'+r.rule,'by_adjusted']:.3f}"
            rows.append([RULES[r.rule],f"{r.net:+.2%}",f"{r.drawdown:.2%}",f"{r.sharpe:.2f}",
                         f"{r.invested:.1%}",f"{r.stress:+.2%}",p])
        frame=pd.DataFrame(rows,columns=["规则","累计净收益","最大回撤","年化夏普","持仓天数占比","双倍成本净收益","BY 调整 p"])
        cards.append(f'<details open><summary>{NAMES[sym]}　{sym}</summary>{table(frame)}</details>')
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>A 股中小市值验证</title><style>
body{margin:32px auto;max-width:1010px;padding:0 4%;background:#f4f4ee;color:#1a3433;font:16px/1.7 system-ui}
header{border-top:5px solid #08795c;padding-top:18px}h1{margin:6px 0;font-size:clamp(24px,4vw,40px)}
h2{font-size:21px;margin:0}section,details{background:white;border-radius:10px;padding:22px;margin:14px 0}
p{color:#455752}svg{width:100%;fill:#5e6864;font-size:14px}.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:15px;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:right;border-bottom:1px solid #dce5de}td:first-child,th:first-child{text-align:left}
th{color:#496352}summary{cursor:pointer;font-weight:bold}tr:hover td{background:#eef5ed}</style>
<header>中国 A 股　 /　规模效应与 ETF　 /　离线研究
<h1>中小盘的相对收益对起点敏感</h1>
<p>长期规模因子有正溢价，2015 年以来的不确定性较大。三种择时规则都未跑赢对应中小盘 ETF 的持有基准。</p></header>
<section><h2>同一终点，五个建仓起点</h2><p>每年首个交易日开始模拟，持有至 2026 年 11 月 30 日。表内为扣费累计收益，各窗口重叠。</p>""" + table(periods.reset_index()) + """
<p>以 2019 年为起点，每只基金独立投入 10 万元。停牌日图中沿用前值。</p>"""+"　　 ".join(keys)+"".join(svg)+"""
</section><section><h2>小盘减大盘的月度收益</h2>
<p>明汯 CH-3 样本截至 2026 年 10 月。SMB 为规模因子收益，未扣零售交易成本。区间由移动区块重采样得到，p 值为均值的双侧检验。</p>"""+premiums+"""
<p>同估值组比较无法排除行业差异，研究未重建全市场个股持仓。各组数据与 ETF 的起点和定义不同。</p></section>
<h2>固定策略对照 · 2019 年至 2026 年 11 月</h2>"""+"".join(cards)+"""
<section><h2>如何读这些结果</h2><p>每 6 个交易日更新信号，隔一个完整交易日再按开盘价模拟。只做多或持现金，现金收益设为零。
单边佣金万三、最低 5 元，另计每份 0.001 元摩擦。未卖出的份额按期末收盘价计值，分红及份额转换单独入账。</p>
<p>持仓少也会降低回撤。BY 校正覆盖九组择时相对各自持有基准的月收益差。未使用封存样本，未连接账户。</p></section></html>"""


def report(parent):
    with attempt(parent,"ashare_report") as root:
        (root/"dashboard.html").write_text(render(parent),encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("parent",type=Path)
    report(cli.parse_args().parent)
