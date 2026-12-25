"""Optional local chart of the reproduced drawdown and the lagged trend."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.ashare_indices import load_indices, ROOT


def chart(a,b,dest):
    if a.resolve()==b.resolve() or digest(a/"complete.json")!=digest(b/"complete.json"):
        raise ValueError("matching replications required")
    for folder in (a,b):
        for name in ("episode.json","daily.csv","states.csv","code.csv","sector.csv","pnl.parquet","plan.json"):
            checked(folder,name)
    episode = json.loads(checked(a,"episode.json").read_bytes())
    peak, trough, end = [pd.Timestamp(episode[k]) for k in ("peak","trough","recovery")]
    data = pd.read_csv(checked(a,"daily.csv"),parse_dates=["date"],index_col="date").loc[peak:end]
    close = load_indices()["000852"].close
    lag = (close/close.rolling(200).mean()-1).shift().loc[data.index]
    np.testing.assert_array_equal(lag.lt(0),data.state.str.startswith("below"))
    values = data[["net","pool","000852"]].copy()
    values.iloc[0] = 0.
    values = (1+values).cumprod()-1
    np.testing.assert_allclose(values.at[trough,"net"],episode["returns"]["net"],atol=1e-12)
    rebound = (1+values.at[end,"net"])/(1+values.at[trough,"net"])-1
    x = np.arange(len(data))
    mid = data.index.get_loc(trough)
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"font.size":10})
    fig,(top,bottom) = plt.subplots(2,1,figsize=(11,6),sharex=True,height_ratios=[3,1])
    fig.subplots_adjust(left=.084,right=.94,top=.8,bottom=.16,hspace=.23)
    fig.text(.084,.927,"100–200 亿元低波动组合  |  最大回撤与恢复",fontsize=17,weight="bold",color="#153753")
    fig.text(.084,.87,f"以峰值收盘为起点     ·     下跌 {mid} 个交易日     ·     谷底后 {len(x)-1-mid} 个交易日反弹 {rebound:.2%}",color="#465c71")
    for ax in (top,bottom):
        ax.axvspan(0,mid,color="#fef4ed")
        ax.axvspan(mid,x[-1],color="#edf7f6")
        ax.axvline(mid,color="#b96c42",lw=1,ls="--")
        ax.grid(axis="y",color="white",lw=1.3)
        ax.axhline(0,color="#98a9b3",lw=.8)
        ax.set_xlim(0,x[-1])
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7,colors="#43566c")
    for key,label,color in [("net","模拟组合（扣费）","#083e65"),("pool","共同池（等权毛收益）","#07857b"),("000852","中证 1000 价格指数","#ad622c")]:
        top.plot(x,values[key],color=color,lw=2 if key=="net" else 1.3,label=label)
    top.legend(loc="lower left",ncol=3,framealpha=1,edgecolor="none",fontsize=9)
    top.set_ylim(-.44,.10)
    low = values.at[trough,"net"]
    top.scatter(mid,low,s=40,color="#083e65",zorder=4)
    top.annotate(f"谷底 {low:.2%}",(mid,low),xytext=(10,-14),textcoords="offset points",color="#083e65")
    bottom.plot(x,lag,color="#64439c",lw=1.5)
    bottom.set_title("中证 1000 前收盘价相对前一日 200 日均线的偏离",loc="left",fontsize=10)
    ticks = [0,60,mid,190,240,len(x)-1]
    bottom.set_xticks(ticks,[data.index[i].strftime("%Y-%m-%d") for i in ticks])
    fig.text(.084,.035,"横轴按交易日等距排列。恢复日为模拟净值首次收盘重回前高的日期。仅用于已查看历史的风险诊断。",fontsize=9,color="#465c71")
    fig.savefig(dest/"drawdown.png",dpi=145)
    plt.close(fig)
    save(dest/"source.json",dict(deploy=False,holdout=False,rebound=rebound,
         days_below=int(lag.iloc[1:].lt(0).sum()),sessions=len(x)-1,matplotlib=matplotlib.__version__,
         inputs={str(p):digest(p) for p in [a/"complete.json",b/"complete.json",ROOT/"manifest.json",Path(__file__)]}))
    print(rebound,lag.iloc[1:].lt(0).sum(),len(x)-1)


if __name__=="__main__":
    a,b = map(Path,sys.argv[1:])
    with attempt(a,"r15_plot") as folder:
        chart(a,b,folder)
