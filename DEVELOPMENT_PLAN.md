# 开发计划与运行入口

在项目根目录执行。当前机器已校验本地 .deps 中的 DuckDB 和 LightGBM。全量测试与模型实验使用 Python 3.10 虚拟环境及 python -m pip install ".[test,models,stream]"，已安装依赖时无需重复安装。

```powershell
$env:PYTHONPATH = '.deps'
python -m pytest -qs
$batch = python -m quant.research --month 2025-01 --fetch
python -m quant.audit $batch
python -m quant.factors $batch
```

缓存完整后去掉 --fetch 即只读本地数据源。每次输出新目录。核对 complete.json，失败或中断目录不可用于后续流程。日志中临时目录的 UUID 源于失败路径测试。

|阶段|本轮状态|后续验收|
|---|---|---|
|1 基础研究|工程验收通过，用户待验收|6 份快照、30 份基准账本，双跑一致|
|2 因子研究|最小流程通过|4 因子、120 项分期限诊断、24 组扣费回测、6 个投票模型和文件式试验记录。后续增加跨批搜索预算、稳定性及去冗余|
|3 独立验证|研究回放通过，账户验收待办|事件撮合、滚动与扩展、清除与隔离、HAC、区块重采样、DSR、PBO、成本压力和合成封存已测。独立环境正向验收与最终封存未运行|
|4 AI 优化|受限优化流程通过|模板生成、因子选择、GP 贝叶斯搜索、代码导出、逐月独立复核。尚未接入自由生成的 LLM 或跨项目预算服务|
|5 组合风控|研究回放通过|9 种组合、状态、归因、风险预算、逐时风控及原子订单测试。真实保证金、穿透合并持仓与交易所强平尚未验证|
|6 交易监控|历史连续模拟及公开行情观察通过|市价与限价 IOC、恢复核账、风险锁、监控报告。公开流仅观察，未做常驻实时撮合|
|7 自主运行|受控历史调度通过|自动生成、验证、筛选、降权、暂停、淘汰与审计。固定模板和本地预算，未启用无人值守常驻服务|

## 当前运行入口

[模拟交易监控](experiments/7d5611c8adb24925aa4315995475ac5b/dashboard.html) 和 [自动研究审计](experiments/631ee0c4b3654936943dcfec0cf72f15/dashboard.html) 是本地结果。仅打开报告不消耗额度。独立账户继续暂缓，所有入口均无实盘能力。

```powershell
$env:PYTHONPATH = '.deps'
python -m pytest -qs
python -m quant.history
python -m quant.station
```

首次缺少缓存时用 `python -m quant.history --fetch` 核验下载 16 个月。运行 `python -m quant.supervisor` 自动顺序执行基准模拟、模拟报告、研究和研究报告，打印四个目录。可传已完成的 station 目录复用输入。使用新目录时保留旧批。研究命令消耗一个共享额度，本轮结束共使用 6/8 批。研究目录出现 STOP 文件时在下一个检查点终止并保留失败记录。仅刷新页面可运行以下命令。

```powershell
python -m quant.paper_report experiments/5d785bb6b1064cfc9da05ad7387a349e
python -m quant.research_report experiments/5f2c8ada9d985769b3d592816793f5ce
```

Windows 公开行情短测使用 `python -m quant.stream --windows --seconds 15 --limit 12`，需要 PowerShell 7。REST 收盘快照用 `python -m quant.stream --snapshot`。本机 Python WebSocket 代理握手未成功。不要将实时观察月份当作封存数据。

146 项测试通过，83 份文件复现。下一步需在真实跨小时观察中检验长连接断线恢复。若要引入常驻服务、跨进程订单存储或私有权限，应先确认新边界。没有候选通过最终准入。

## 独立验证和模型重放

独立账户方案已批准，按用户要求暂缓创建。[账户规程](docs/HOLDOUT.md) 与研究命令分开。当前不允许晋级。以下只使用 2025 年 1 至 4 月研究样本，已缓存时省略下载命令。

```powershell
$env:PYTHONPATH = '.deps'
python -c "from quant.validation import MONTHS,SYMBOLS,load; [load(s,'1h',m,True) for s in SYMBOLS for m in MONTHS]"
$validation = python -m quant.validation
if ($LASTEXITCODE) { throw 'validation failed' }
python -m quant.models $validation
```

## 优化、组合与离线监控

当前可直接查看 [仪表板](experiments/2dfd8d536b8d444685d25638241549a3/dashboard.html)。生成物保存在本地，未入 Git。重跑搜索会消耗一个批次额度。仅查看已有报告不消耗额度。

```powershell
$env:PYTHONPATH = '.deps'
$models = 'experiments/ef290c589917425fbcabf8609b43a256'
$search = python -m quant.workflow $models
if ($LASTEXITCODE) { throw 'search failed' }
$portfolio = python -m quant.allocation $search
if ($LASTEXITCODE) { throw 'allocation failed' }
$monitor = python -m quant.monitor $portfolio
if ($LASTEXITCODE) { throw 'monitor failed' }
Join-Path $monitor dashboard.html
```

无上述本地父批时先运行上一节，将模型步骤输出目录赋给 $models。结果以 complete.json 和文件摘要为准。103 项测试通过，两轮 99 份输出一致。优化与组合两组的最小 BY 调整 p 值均为 1，无策略晋级。下一步优先验证更长窗口及底层净持仓风险，再考虑连续模拟。禁止将已查看月份重新封存。

## A 股固定验证

[中小市值报告](experiments/4c47b9b6b7724ef18d2c21ed4271c972/dashboard.html) 与 [口径](docs/ASHARE_SOURCES.md)。已有本地快照时执行以下离线命令。首次获取用 python -m scripts.ashare_size --fetch、python -m scripts.ashare_indices --fetch、python -m scripts.ashare_etfs。旧快照不可覆盖，源数据更新后须核实摘要。

```powershell
$env:PYTHONPATH = '.deps'
$study = python -m scripts.ashare
if ($LASTEXITCODE) { throw 'study failed' }
python -m scripts.ashare_report $study
```

该研究独立于永续合约流程，未接入交易或改动主管预算。个股选股需要历史逐日市值、成分、停复牌、退市、分红和涨跌停等时点数据。

## 沪深 20–500 亿元个股研究 · 2026-12-19

[离线分期报告](experiments/6c275bed03914636b9dc87ddcb47d3ad/dashboard.html) · [固定方案和复现命令](docs/CN_SELECTION.md) · [验证](docs/LOGS/cn-audit.txt)。已完成历史股本及年报对齐、日线断档修复、四档单因子与组合回放、交易成本压力和独立核账。2020–2025 共 72 个持有月。后段 2023–2025 相对两种同档基准的检验均无 BY 校正后 q < 0.05 的正向超额，维持研究状态。停止在该样本调参，未部署。

下一轮将优先检验 100–200 亿元低波动和 200–500 亿元换手缓冲。需先取得当时的行业分类和原始披露版本，校验风险暴露、开盘资金与交易容量，预设对照并使用未查看的新增时期。禁止将本轮历史作为独立封存样本。README 待用户明确验收后再补个股入口、命令和局限。

## 2026-12-20 · 季度与行业对照

[分期图表](experiments/b527c780a4234d07961129871836afff/dashboard.html) · [复现指南](docs/CN_ROUND2_RUN.md) · [核验](docs/LOGS/2026-12-20.md)。两档 24 条固定回放已复现。行业相对约束降低了调仓首日的板块偏离，但不能确定带来稳定超额。100–200 亿更宽留仓的正收益经成本压力后消失。200–500 亿更宽留仓降低换手但拖累新增期收益，保留原门槛对照。当前均不晋级。下一阶段优先取得首次披露的现金流原值、未追溯改编的行业发布档案与集合竞价可用量，后续新增时段复核，停止对本轮窗口调参。独立账户暂缓，实盘关闭。

## 2026-12-20 · 第三轮沪深时点与成本

[图表](experiments/6603d99ef68242b0baa16b742bc75303/dashboard.html) · [复现指南](docs/CN_ROUND3_RUN.md) · [独立核账](docs/LOGS/r3-audit.txt)。两档 24 条路径、83 个持有月，双跑一致。273 项测试通过。留仓缓冲降低双边换手，但小档年化回落，大档微弱优势对换股核销敏感。历史 12 项校正后均不显著，保留原规则作研究对照，未部署。禁止将截至 2026-11 的已查看时期重新封存。

后续先取得多版本首发报表与更密集的当期行业档案，建立换股权益和真实可用时间的核账样本，核对集合竞价容量。修改核心成交或持久化协议前另行确认。采用新的未查看时段进行前向验证。本轮用户验收待办，README 暂不改。独立账户暂缓，禁止实盘。

## 2026-12-20 · 第四轮归因

[结果](docs/CN_ROUND4_RUN.md) · [分月报告](experiments/d6c7a3a128254534bf81900a3c510660/dashboard.html)。四条既有路径 332 个策略月对账通过。低波动版 2026 年截至 11 月相对收益集中于共同池下跌月份，两档首日实现差异均值得继续核对。下一步区分前收至开盘的持仓风险与开盘后现金约束，继续补首发报表和公司行动数据。保留既定对照，不在已查看样本调参，未晋级。

首日分解已完成双跑。最大的估算拖累来自未投入现金。下一步须核验真实盘中成交与卖款可用时点，再判断有无可执行的改进。暂不更改撮合引擎、准入标准或交易权限。

## 2026-12-20 第五轮

[首日补买结果](docs/CN_ROUND5_RUN.md) 已双跑。保留原策略。后续需未查看月份和真实资金可用时点，未改撮合或启用实盘。

## 2026-12-20 · 第六轮因子增删

[交互报告](experiments/5a40c43c3ee24fea84ce2f22f21b2a1c/dashboard.html) · [结果及命令](docs/CN_ROUND6_RUN.md)。28 路回放与核账已完成，325 项测试通过。小档保留原版。大档删流动性评分的历史回撤降低，扣费年化未改善。股息率对 2020 年敏感，动量近期表现缺跨期证据。12 项配对检验校正后均不显著。后续在未查看的完整月份固定记录原版与候选差异，先解决首发数据及公司行动限制，停止在此窗口调权。账户暂缓，实盘禁止。

## 2026-12-20 第七轮精简
[结果](docs/CN_ROUND7_RUN.md)。保留两档原版 2 和 4 项评分，轻量入口跳过无用计算。10 路双跑一致，332 项测试通过。大档去流动性在双倍压力下接近边界，仅保留研究记录，不根据同一窗口放宽阈值。独立账户暂缓，禁止实盘。

## 2026-12-20 第八轮
[逐年诊断及计时](docs/CN_ROUND8_RUN.md) 完成。保留 2 和 4 项评分，6360 条目标一致，335 项测试通过。等待新完整月对照，暂缓独立账户，禁止实盘。

## 2026-12-20 第九轮
[成本归因](docs/CN_ROUND9_RUN.md) 已复核，341 项测试通过。保留两档评分与原成本门槛。下一完整月关注小额调仓佣金，暂缓独立账户，禁止实盘。

## 2026-12-20 第十轮
[最低佣金](docs/CN_ROUND10_RUN.md) 已拆分，344 项测试通过。保留原版，不统一过滤小单。后续仅研究信号时已有仓位的微调，另验跟踪偏差。独立账户暂缓，禁止实盘。

## 2026-12-20 第十一轮
[大档微量加仓](docs/CN_ROUND11_RUN.md) 常规双跑一致，350 项测试通过。冻结 5000 元候选，下一步验证双倍压力及行业偏离，保留原策略。禁止实盘，账户暂缓。

## 2026-12-21 第十二轮
[压力与行业偏离](docs/CN_ROUND12_RUN.md) 复核完成，355 项测试通过。双倍成本下年化仅增加 2.65 基点，平均现金与行业偏离上升。保留原版，停止同窗阈值搜索，等待新完整月份。账户暂缓，禁止实盘。

## 2026-12-21 第十三轮
[小档分批建仓](docs/CN_ROUND13_RUN.md) 完成，362 项测试通过。整笔优先减少碎单，但两日金额覆盖下降，收益对排队顺序敏感。保留比例分配，停止在同一窗口挑选排队顺序。独立账户暂缓，禁止实盘。

## 2026-12-21 第十四轮
[前收余量补买](docs/CN_ROUND14_RUN.md) 完成，368 项测试通过。常规两日覆盖增加 0.155 个百分点，节费 43.16 元，不增加调度复杂度。保留原版，等待未查看月份。账户暂缓，实盘禁止。

## 2026-12-21 第十五轮
[回撤和市场状态](docs/CN_ROUND15_RUN.md) 已核对，372 项测试通过。小档最大回撤及其恢复期全部处于前收中证 1000 低于 200 日均线的状态，保留原版，不追加择时规则。账户暂缓，实盘禁止。

## 2026-12-21 第十六轮
[新增因子](docs/CN_ROUND16_RUN.md) 复算完成，377 项测试通过。保留大档账面市值比研究候选，复核历史财报版本与时点优先，不改变默认策略。独立账户暂缓，实盘禁止。

## 2026-12-21 第十七轮
[账面市值比时点核验](docs/CN_ROUND17_RUN.md) 完成，385 项测试通过。两种更新方案持仓相同，财报年龄中位数仍为 457 天。保留原默认策略。后续优先验证历史首发版本，不将外部 PB 直接用于选股。暂缓账户，实盘禁止。

## 第十八轮技术因子
[双档增量验证](docs/CN_ROUND18_RUN.md)已完成，未晋级。后续优先分解 RSI 全截面排序与入选组合的差异，不调窗口或反转方向。

## 第十九轮风险过滤
[四项单独过滤](docs/CN_ROUND19_RUN.md)通过双跑及年度复核。两档不变，待新数据跟踪大档下行波动和跳空，未封存。

## 第二十轮联合与新仓过滤
[14 路验证](docs/CN_ROUND20_RUN.md)完成。保留原版。新仓联合和新仓跳空列入观察，后续用等排除比例对照区分过滤强度与信号互补。

## 第二十一轮等强度过滤
[双向匹配](docs/CN_ROUND21_RUN.md)完成。简化候选只用原强度新仓跳空，下行波动归档，正式策略不变。等待新增数据。

## 第二十二轮留仓缓冲
[十二路回测](docs/CN_ROUND22_RUN.md)完成。三倍范围降低换手但恢复更慢，研究候选保留两倍。正式策略不变，等待新增数据复核。

## 第二十三轮第五因子
[账面市值比](docs/CN_ROUND23_RUN.md)已接入大档离线模拟。近年落后、估值暴露重叠，未通过多重校正。正式默认版不变。

## 第二十四轮估值权重
[六版对照](docs/CN_ROUND24_RUN.md)完成。等权研究基线维持，各 15% 作为低集中度观察版本，等待新数据。正式默认版不变。
