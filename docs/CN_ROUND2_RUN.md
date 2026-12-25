# 沪深个股第二轮复现

[报告](../experiments/b527c780a4234d07961129871836afff/dashboard.html)　[汇总](../experiments/5aba77bae92f4f3bba933c45bc89a2ac/summary.csv)　[预设方案](SPEC/CN_ROUND2.md)　[审计记录](LOGS/2026-12-20.md)

## 数据和边界

- 先保留[上轮归档与原版实验](CN_SELECTION.md)。本次新取的 2026 年 1–9 月共有 181 个交易日、5243 只股票、941327 行，包含 7 只原数据源断档个股的 445 行补充行情。延用既有历史名册，缺报价、整理期涨跌停、退市零回收、红利再投资及开盘资金重配仍为近似。股票数量不代表每月可投数量。
- [东方财富](https://data.eastmoney.com/bbsj/) 2017Q1–2026Q3 累计 191693 条报告，主表与缺失股票 F10 补表均按可用日使用。实际信号最多用至 2025 中报。2017–2025 年 175977 个报告股本匹配另以 DuckDB 按生效日与公告日复核。缺失报告股本不反推。每股经营现金流与既有公开档案的 180137 个有效交集中，176304 个相差不超过 0.0001 元，未据此改写原值。季报与年报的质量计算方式、选股权重均有变动，不能把差异全归于财务更新速度。
- [Qlib 历史区间](https://huggingface.co/datasets/joshuaxql/qlib_data) 依上月底生效成员生成次月 1 日快照。当月末仅匹配最近一期整表，不沿用消失成员。申万一级 31 类按经济含义合并为 20 板块。2014、2021 版由供应商追溯统一，生效日并非独立核实的公告时间。[BaoStock](https://www.baostock.com/mainContent?file=stockIndustry.md) 另核对金融、地产、农业、交通、公用事业五组，2019、2020、2025 年 10 月末附近分别吻合 461/475、478/500、489/506。不同分类法不等同，不保证行业完全准确。
- 共同池 86048 个股票月，占两档原池 92463 个股票月的约 93%。使用季度数据后期末距决策日中位数从 698 天降至 487 天。报告未取得所有原始首次披露版本。行业中性目标只在 20 板块级别成立。行业偏离取组合股票权重与共同池板块权重之差绝对值合计的一半，按调仓次日收盘度量并剔除现金，未匹配的旧持仓单列。延迟情景调整发单日和定仓股数，不报首日偏离。压力情景从 2020 年初独立运行，手续费变化会改变整手和后续持仓。空仓起步版从 2025 年 12 月末重置名单和资金。
- summary.csv 的 net、drawdown、target_gap、filled_gap 为小数，pool 在新时期为累计毛收益，在旧时期为年化毛收益。tests.json 为预设配对检验和矩阵内诊断。2026 前三季不报年化和显著性。首轮已看历史、二轮选题偏差及多次比较限制推论，严禁将新增窗口标记为封存样本。

## 离线重跑

在项目根目录执行。已有上轮重建时可直接复用下列固定路径。新重建时以实际返回目录替换。两个新运行目录分别替换其后的参数。

```powershell
$env:PYTHONPATH='.deps'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m pytest -qs
python -m scripts.cn_industry --audit
python -m scripts.cn_rebuild
python -m scripts.cn_round2 experiments/65e1e35e1d1b4f3f8f51903af5e89736
python -m scripts.cn_round2 experiments/65e1e35e1d1b4f3f8f51903af5e89736
python -m scripts.round2_audit experiments/5aba77bae92f4f3bba933c45bc89a2ac experiments/455e1bec5b8b4e529a9bf43095f1f53e
python -m scripts.round2_report experiments/5aba77bae92f4f3bba933c45bc89a2ac
```

新机器还需要旧实验及其输入、已核对的三张行业抽查表和固定的公开数据文件。已有上轮缓存时可依次运行 python -m scripts.cn_quarter --fetch、python -m scripts.cn_quarter --seed --fetch、python -m scripts.cn_extension --fetch、python -m scripts.cn_industry --fetch。行业抽查表独立保存在 data/ashare/industry/，不参与选股。外部源发生变化不能保证重新下载与旧版一致。所有实验使用独立目录，失败记录保留，未连接交易或审批账户。
