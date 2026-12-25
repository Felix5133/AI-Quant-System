"""Read-only post-replay diagnostics. No feedback into ranking or order sizing."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.workflow import attempt, checked
from quant.research import digest, save
from scripts.ashare_indices import load_indices
from scripts.cn_report import chart, table, PALETTE
from scripts.cn_execution import _fees
from scripts.cn_study import metrics
from scripts.r3_audit import accounts, check_orders, BANDS, PHASES, RULES
from scripts.r3_market import PREV
from scripts.r3_sector import load_sector
from scripts.r3_study import ROOT

LABELS = dict(zip(RULES, [
    "申万对照","历史行业","现金流原值","按可见日","留仓缓冲","同业抽样",
    "双倍摩擦","三倍摩擦","容量降至 1/5","晚一日","财报晚 31 天","千万元"]))
PERIODS = dict(history="2020–2025",seen="2026 年 1–9 月",new="2026 年 10–11 月")
# Ratio in ten-thousandths, rounded down to full shares. Sources in CN_ROUND3_RUN.
SWAPS = {
    "2021-09-13": ("600068","601868",44337,"2021-09-28"),
    "2023-03-17": ("002013","600372",6647,"2023-04-19"),
}


def recoveries(daily, marks, panel, days):
    """Post-hoc cash sensitivity only. Do not feed proceeds into position sizing."""
    rows = []
    for row in daily[daily.writeoff.gt(0)].itertuples():
        old,new,ratio,listing = SWAPS[row.date.strftime("%Y-%m-%d")]
        prior = days[days.get_loc(row.date)-1]
        previous = marks.loc[(marks.strategy==row.strategy)&(marks.date==prior)&
                             (marks.code==old),"value"].item()
        history = panel.xs(old,level="code").loc[:prior]
        price = history.loc[history.tradable,"close"].iloc[-1]
        shares = round(previous/price)
        np.testing.assert_allclose([previous,shares*price],row.writeoff,atol=1e-6,rtol=0)
        listing = pd.Timestamp(listing)
        quote = panel.loc[(listing,new)]
        if (not panel.loc[(row.date,old),"delisted"] or listing<=row.date
                or not quote.tradable or not np.isfinite(quote.open) or quote.open<=0):
            raise ValueError("unverified swap or first listing price")
        replacement = shares*ratio//10000
        value = replacement*quote.open
        mult = {"double":2,"triple":3}.get(row.strategy.split("/")[1],1)
        charge = sum(_fees(value,True,int(listing.strftime("%Y%m%d")),mult))
        rows.append(dict(strategy=row.strategy,removed=row.date,old=old,shares=shares,
            writeoff=previous,listing=listing,new=new,ratio=ratio/10000,replacement=replacement,
            price=quote.open,fees=charge,net_credit=value-charge))
    return pd.DataFrame(rows)


def industry_drift(marks, sample, sector, days):
    """Fix both the reference pool and the classification at the prior signal."""
    dates = pd.Series(days, index=days)
    signals = dates.groupby(days.to_period("M")).last().shift()
    stocks = marks[marks.strategy.str.endswith(("/timely","/retain"))].copy()
    stocks["signal"] = stocks.date.dt.to_period("M").map(signals)
    stocks["band"] = stocks.strategy.str.split("/").str[0]
    lookup = sample[["date","sector_known"]].drop_duplicates().set_index("date")
    stocks["available_date"] = stocks.signal.map(lookup.sector_known)
    stamps = sector[["code","industry","available_date"]]
    stocks = stocks.merge(stamps, how="left", validate="m:1")
    stocks["industry"] = stocks.industry.fillna("unmapped")
    basket = stocks.groupby(["strategy","date","band","signal","industry"]).value.sum().unstack()
    ref = sample.groupby(["band","date"],observed=True).sector.value_counts(normalize=True).unstack()
    index = basket.index.droplevel(["strategy","date"]).set_names(["band","date"])
    match = ref.loc[index].set_axis(basket.index)
    weights = basket.div(basket.sum(axis=1),axis=0)
    gap = weights.sub(match,fill_value=0).abs().sum(axis=1)/2
    frame = gap.rename("gap").reset_index()
    frame["session"] = days.get_indexer(frame.date)-days.get_indexer(frame.signal)
    if frame.session.min()<1 or frame.gap.max()>1+1e-10:
        raise ValueError("invalid exposure dates or weights")
    return frame


def closed_spells(marks, days):
    # Count uninterrupted nonzero end-of-day positions. Exclude open spells.
    z = marks[["strategy","code","date"]].sort_values(["strategy","code","date"])
    z["day"] = days.get_indexer(z.date)
    z["episode"] = z.groupby(["strategy","code"]).day.diff().ne(1).cumsum()
    durations = z.groupby("episode").agg(strategy=("strategy","first"),
        sessions=("day","size"),last=("day","max"))
    return durations[durations["last"]<len(days)-1].groupby("strategy").sessions.mean()


def diagnostics(root, source):
    def read(name):
        return pd.read_parquet(checked(source,name+".parquet"))
    sample, daily, orders = read("sample"), read("daily"), read("orders")
    fills = check_orders(orders,read("targets"))
    panel = pd.read_parquet(checked(ROOT,"market.parquet"))
    days = panel.index.unique("date")
    marks = accounts(panel,daily,fills,days,all_marks=True).rename(columns={"first_close":"date"})
    swaps = recoveries(daily,marks,panel,days)
    swaps.to_csv(root/"mergers.csv",index=False)
    del panel
    sector = load_sector()
    drift = industry_drift(marks,sample,sector,days)
    first = pd.read_csv(checked(source,"exposure.csv"),parse_dates=["first_close"])
    first = first[(first.stage=="first_close")&first.strategy.str.endswith(("/timely","/retain"))]
    initial = drift.loc[drift.session.eq(1)].set_index(["strategy","date"])
    prior = first.set_index(["strategy","first_close"])
    if len(drift)!=4*(len(days)-1) or len(initial)!=len(prior):
        raise ValueError("missing daily exposure")
    np.testing.assert_allclose(initial.gap,prior.loc[initial.index].total_gap,atol=1e-12)
    drift.to_csv(root/"industry_daily.csv",index=False)
    updates = sector[["available_date","snapshot_date"]].drop_duplicates().set_index("available_date")
    sample["sector_age"] = (sample.date-sample.sector_known.map(updates.snapshot_date)).dt.days
    sample["old_age"] = (sample.date-sample.old_report_date).dt.days
    sample["new_age"] = (sample.date-sample.new_report_date).dt.days
    age = sample.groupby("date").agg(rows=("code","size"),sector_age=("sector_age","first"),
        old_age=("old_age","median"),new_age=("new_age","median"),
        latest_report=("new_report_date","max"))
    age.to_csv(root/"vintages.csv")
    market = load_indices()["000300"].close.loc[days]
    market = market.groupby(days.to_period("M")).last().pct_change().iloc[1:]
    market.index = market.index.to_timestamp("M")
    duration = closed_spells(marks,days)
    summary=[]
    for key, block in daily.groupby("strategy"):
        records = fills[fills.strategy.eq(key)].set_index("date").sort_index()
        stats = metrics(block.set_index("date").loc["2020":"2025"],
                        records.loc["2020":"2025"],market.loc["2020":"2025"])
        credit = swaps.loc[swaps.strategy.eq(key)&swaps.listing.lt("2026-01-01"),"net_credit"].sum()
        summary.append(dict(strategy=key,**stats,swap_credit=credit,
            swap_annual=(1+stats["net"]+credit/block.equity.iloc[0])**(1/6)-1))
    pd.DataFrame(summary).to_csv(root/"metrics_2020_2025.csv",index=False)
    duration.rename("mean_closed_sessions").to_csv(root/"holding_83m.csv")
    old = pd.read_parquet(checked(PREV,"daily.parquet"))
    old = old[old.strategy.str.endswith("/original")].pivot(index="date",columns="strategy",values="returns")
    archive = (1+old.iloc[1:]).groupby(old.index[1:].to_period("M")).prod()-1
    archive.to_csv(root/"round2_original.csv")
    return sample,age,drift,archive,pd.DataFrame(summary).set_index("strategy")


def render(root, source):
    sample,age,drift,old,perf = diagnostics(root,source)
    summary = pd.read_csv(checked(source,"summary.csv"))
    monthly = pd.read_csv(checked(source,"monthly.csv"),index_col=0,parse_dates=True)
    stats = json.loads(checked(source,"statistics.json").read_bytes())
    count = pd.read_csv(checked(source,"coverage.csv"))["size"].sum()
    if len(summary)!=72 or len(monthly)!=83 or stats["trials"]!=12:
        raise ValueError("incomplete comparison")
    old.index = old.index.to_timestamp("M")
    text = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>沪深选股研究 · 留仓缓冲与交易成本</title>
<style>
body{max-width:1140px;margin:24px auto;padding:0 4%;font:15px/1.7 system-ui,'Microsoft YaHei',sans-serif;background:#f3f6f7;color:#183549}
header{border-top:5px solid #09675b;padding:15px 0}h1{font-size:clamp(24px,4vw,36px);margin:6px 0}h2{font-size:21px}
button{cursor:pointer;background:white;color:#244953;padding:10px 18px;border:1px solid #bdcbd1;border-radius:8px;margin:0 6px 5px 0;font:inherit}
button[aria-pressed=true]{color:white;background:#0b665a}article,details{border:1px solid #d9e3e7;background:white;margin:14px 0;padding:18px;border-radius:12px}
summary{cursor:pointer}small,footer{color:#4b626c;overflow-wrap:anywhere}strong{color:#09675b}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:18px;align-items:center}
.scroll{overflow:auto}table{width:100%;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:6px;border-bottom:1px solid #e1e8ed;font-size:14px}th{background:#edf4f5}
td:first-child,th:first-child{text-align:left}article tr:nth-child(4),article tr:nth-child(5){background:#ebf8f2}
span{margin-right:10px;display:inline-block}svg{width:100%;font-size:13px;fill:#436172}
</style><header>沪深个股研究　/　第三轮　/　离线回测
<h1>降低换手后，组合还剩多少收益？</h1>
两档都按行业内排名选股。100–200 亿偏重低波动，200–500 亿等权组合盈利质量、估值、低波动和流动性。
浅绿两行比较同一财务信息下的留仓规则。历史检验未确认缓冲带来超额收益。</header>"""
    for key,label in PERIODS.items():
        text += f'<button data-key="{key}" aria-pressed="{str(key=="history").lower()}">{label}</button>'
    for phase,(start,end) in PHASES.items():
        hist = phase=="history"
        measure = "年化" if hist else "累计"
        text += f'<section id="{phase}" {"" if hist else "hidden"}><h2>{PERIODS[phase]} · 扣费后{measure}收益</h2>'
        text += "净值按窗口起点归一，持仓连续。佣金及冲击按倍数增加，过户费与印花税按原口径。"
        for band in BANDS:
            prefix = band+"/"
            frame = summary[(summary.phase==phase)&(summary.band==band)].set_index("rule").loc[RULES]
            m = monthly.loc[start:end]
            pool = (1+m[prefix+"pool"]).prod()**(1/6 if hist else 1)-1
            heading = f"{band} 亿元　·　共同池等权毛收益 {pool:.2%}"
            if phase!="new":
                ref = (1+old.loc[start:end,prefix+"original"]).prod()**(1/6 if hist else 1)-1
                heading += f"　·　二轮原版 {ref:.2%}"
            curves = ["retain","timely","peer","triple"]
            legend = "".join(f'<span style="color:{c}">━━ {LABELS[k]}</span>' for k,c in zip(curves,PALETTE))
            paths = chart((1+m[[prefix+k for k in curves]]).cumprod())
            rows = [[LABELS[k],f"{(r.annual if hist else r.net):.2%}",f"{r.drawdown:.2%}",
                     f"{r.turnover:.2f}",f"{r.fees:,.0f}"] for k,r in frame.iterrows()]
            grid = table(pd.DataFrame(rows,columns=["规则",measure+"收益","最大回撤","换手倍数","成本 / 元"]))
            text += f'<article><strong>{heading}</strong><div class="grid"><div>{legend}{paths}</div>{grid}</div></article>'
        if hist:
            checks=[]
            for name,mean,row in zip(stats["names"],stats["means"],stats["columns"]):
                band,pair = name.split("/")
                left,right = pair.split("-")
                lo,hi = row["bootstrap_mean_ci95"]
                checks.append([band,LABELS[left]+" 减 "+LABELS.get(right,"共同池毛收益"),
                    f"{mean:.3%}",f"{lo:.3%} 至 {hi:.3%}",f'{row["hac_p"]:.3f}',f'{row["fdr_by"]:.3f}'])
            text += "<details><summary>12 项历史配对检验 · 72 个月，双侧 HAC 和 BY 校正</summary>"
            text += table(pd.DataFrame(checks,columns=["亿元","比较","月均差","区块抽样 95% 区间","p","q"]))+"</details>"
            text += """<details open><summary>换股核销对多因子比较的影响</summary>
原模型将葛洲坝、中航机电退市持仓核销为零。下表单列按换股比例取整、流通首日开盘估值、扣除卖出费用后
保留现金至 2025 年末的敏感性。未重新配置资金，未改变主回测或检验。"""
            rows = [[LABELS[k],f"{r.annual:.2%}",f"{r.writeoff:,.0f}",f"{r.swap_credit:,.0f}",f"{r.swap_annual:.2%}"]
                    for k in ("timely","retain","double","triple") for r in [perf.loc["200-500/"+k]]]
            text += table(pd.DataFrame(rows,columns=["200–500 亿","原年化","核销 / 元","估算净回收 / 元","含回收年化"]))+"</details>"
        else:
            text += "短窗口不年化，不作显著性判断。2026 年 10–11 月为本轮新增观察，所有数据均已查看。"
        text += "</section>"
    rows = []
    for name,g in drift.groupby("strategy"):
        band,rule = name.split("/")
        rows.append([band,LABELS[rule],*[f"{g.loc[g.session.eq(i),'gap'].mean():.2%}" for i in (1,2,5)],
                     f"{g.gap.mean():.2%}"])
    text += "<details open><summary>行业偏离 · 按全部 83 个持有月统计</summary>"
    text += table(pd.DataFrame(rows,columns=["亿元","规则","第 1 日","第 2 日","第 5 日","全期日均"]))
    text += f"""剔除现金后，对实际股票权重与信号日共同池行业权重求绝对差之和的一半。首日卖出款次日才能用于买入。
</details><footer>共同池 {len(sample):,} / {count:,} 个股票月。{(age.sector_age>365).sum()} 次分类更新距信号超过一年，
最长 {age.sector_age.max()} 天。财报采用档案可见日，缺少完整首次披露版本。2026 年样本尾端的修订覆盖不同。
<br>各规则从 100 万元起步，千万元情景除外。换手为区间双边总额相对前日权益的逐日比率之和。二轮原版沿用旧样本与成交模型。
共同池毛收益未扣费。无封存验证，禁止实盘。实验 {source.name}</footer>
<script>for (let b of document.querySelectorAll('button')) b.onclick=()=>{{
for (let s of document.querySelectorAll('section')) s.hidden=s.id!==b.dataset.key;
for (let t of document.querySelectorAll('button')) t.setAttribute('aria-pressed',t===b)}}</script></html>"""
    (root/"dashboard.html").write_text(text,encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    source=parser.parse_args().source
    with attempt(source,"cn_third_report") as root:
        save(root/"source.json",dict(inputs={str(p):digest(p) for p in [
            source/"complete.json",PREV/"complete.json",ROOT/"complete.json",Path(__file__),
            Path("data/ashare/index/manifest.json"),Path("data/ashare/r3_sector/manifest.json"),
            *(Path("scripts")/(m+".py") for m in ["r3_audit","r3_sector","cn_execution",
                                                    "cn_study","ashare_indices","cn_report"])]}))
        render(root,source)
