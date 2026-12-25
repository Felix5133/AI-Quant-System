# 沪深个股四因子研究

## 预先固定的比较

2026-12-19，首次测算前记录。只在本地复用实验登记、统计及历史行情。总市值按人民币亿元切为 [20,50)、[50,100)、[100,200)、[200,500)。2018 年起预热，2019 年 12 月末起发信号，2020–2022 为前段，2023–2025 为时间外复核，跨年连续持仓。全部为公开研究样本。无封存、无调参循环、无上线或准入。

- 沪深普通 A 股，按每个月末实际记录重建，排除 ST、停牌、有效交易历史或财报不足者。总股本按生效与公告较晚者严格早于决策日，乘未复权收盘价，不使用流通市值替代。另与独立年末估值快照交叉核查。年报按披露、更新、入库中最迟日期严格滞后，限报告期距信号 1095 天内。历史股本、披露版本和退市覆盖必须报告限制。
- 每个区间内部排序。盈利质量取 ROE、经营现金流相对盈利的差额除以每股净资产，两项百分位等权。高分偏好持续盈利和现金支持，金融企业现金流口径、资本开支周期可能削弱解释。估值取归母净利润除以市值，允许亏损，周期高点可能造成价值陷阱。低波取过去 60 交易日复权收益标准差的相反数，可能只反映防御行业暴露。流动性偏好近 20 日成交额中位数大、单位成交额的绝对收益冲击低的企业，易受题材拥挤影响。至少 55 个有效收益及 18 天有量，成交中位数至少 1000 万元。
- 四项各自排序和四项等权均取前 30 只。优化只增加一项预设换手缓冲，原目标仍在前 60 名内优先保留，剩余空位按复合分补足。同池可交易基准用固定代码散列顺序等权取 30 只，避免按代码自然顺序集中某板块。少于 30 只时空缺留现金。另报全池等权收盘毛收益、宽基价格指数，独立检查对单一基准的敏感性。
- 每档 8 条固定回放，包括同池对照、四个单因子、等权组合、缓冲组合和缓冲组合双倍摩擦。每条初始 100 万元。月末收盘发信号，次交易日开盘起撮合。仅多头，不使用杠杆。全部保存，禁止根据复核结果更换评估方案。
- 各期以 4 档 × 6 个目标组合的月度净收益相对同档可交易对照之差，合并做 HAC、区块重采样及 BY 多重校正。全池毛收益对照作为第二个敏感性检验。按下一月收盘对收盘观察 Rank IC 和分组差，仅作因子诊断。后段只用于复核，不根据结果改变参数。36 个月不足以证明收益持续，不推断封存集表现。

### 数据可得性补充（首轮测算之前）

东方财富年报主表存在晚更新且未包括部分退市企业。F10 补表的更新习惯可能不同，两者统一至少等到报告期后第二年 5 月 1 日之后，并取与实际可用日较晚者。按日线档案定期重建，不以当前是否上市为筛选条件。检查更宽的、不要求年报的流动性合格池。退市日或之后首个开市日按零回收，未明确退市的长停按交易模块保守计值。按复权价计算毛收益，因停牌缺失向前带入最近价格，最多 60 个交易日。F10 补表进入因子计算。年末估值与月界行情核对只用于质量检查。不得使用任何未来退市标记提前排除样本。


### 数据修复记录

第一轮 47d03651 的程序执行完毕，结果因数据问题作废。2021 年 5 月 17 日原日线切换来源后出现大量未来退市票同时消失，8 月 10 日触发 19 个组合错误核销。新回放保持相同因子、窗口、资金、成本与统计口径。按历史上市范围用 BaoStock 的未复权价格、实际成交额、ST 与停复牌状态补缺。腾讯未复权日线和 Qlib 历史 ST 区间仅核对。先按生效日对齐复权因子，既有历史快照保持不变。证券 300114 于 2025-02-17 变更为 302132，按[公司公告](https://static.cninfo.com.cn/finalpage/2025-02-15/1222544408.PDF)衔接为同一研究标识，跳过改码日错误复权重置，未发生退市核销。600485 自 2020 年已暂停上市且不进入整理期，参见[上交所公告](https://www.sse.com.cn/disclosure/announcement/listing/stock/c/c_20210525_81710479.shtml)。

### 复现与证据

- 股价、后复权因子、ST 和历史名册取 [CryUshio 公共档案](https://huggingface.co/datasets/CryUshio/ashare-market-base)。保留本地分片和 SHA256。另用 [QuantMind 数据说明](https://oss.quantmindai.cn/data-download.html) 所列的魔搭日线和总市值核对，未使用其未来收益标签。年报和股本来自[东方财富公开数据](https://data.eastmoney.com/bbsj/)，字段及 URL 固定在 cn_financial.py 和各页原始归档。补行情用[BaoStock](https://www.baostock.com/)历史接口，抽查[腾讯示例](https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sz000005,day,2021-05-17,2023-08-31,640,)和[历史风险警示表](https://huggingface.co/datasets/joshuaxql/qlib_data)。数据限本地研究，未打包分发。
- 决策依据参考 [Sloan 的应计和现金流研究](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2598)、[中国规模与估值](https://www.nber.org/papers/w24458)、[波动率横截面](https://www.nber.org/papers/w10852) 与 [Amihud 非流动性指标](https://www.cis.upenn.edu/~mkearns/finread/amihud.pdf)。这里的指标是简化代理，流动性方向偏向执行便利，未直接复刻论文组合。
- 佣金单边 3 bp、每笔最低 5 元，滑点和冲击合并单边 5 bp。卖方印花税 10 bp，[2023-08-28 起减半](https://www.mof.gov.cn/jrttts/202308/t20230828_3904235.htm)。过户费双边 0.2 bp，[2022-04-29 起 0.1 bp](https://www.chinaclear.cn/zdjs/editor_file/20220701154723234.pdf)。按上次有效成交额 1% 模拟容量。按信号收盘价取整，普通股整百，科创板起点 200 股。先卖后买，未成交延续到下次目标替换。开盘触及不利方向涨跌停时不成交，参考价优先使用源字段或由复权比例反推。每日每票至多一笔，日内不回转。
- 个股日线缺失或停牌禁止成交，连续缺报价超过 60 个交易日核销。主档以成交量额识别全天停牌，可能含开盘时未知的日终状态。ST 标识、除权与停复牌不保证完整，异常复牌、新股及退市整理期价格限制只有近似。以复权比近似红利再投，未逐笔重建股息税和到账。真实交易容量、队列、撤单及异常无法据此确认。期末按收盘市值，不强平。配股、重组、优先股以及金融企业现金流口径仍会影响因子。行业分类为当前版本，未用于历史筛选或中性化。
- summary.csv 的年化为按整月数折算的复合收益。日夏普用实际交易日密度、零无风险收益率，日胜率等针对净值变化，双边换手按买卖额合计除以前一日权益。β 和截距按月度相对于沪深 300 价格指数估计。inference.json 的 HAC 与区块抽样以月为单位，BY 每组 24 项。DSR、PBO 仅为各矩阵内部探索性诊断，未计入历史其他研究。没有计算按税务批次的交易胜率、持仓时长或行业调整后 Alpha。
- 月份在 ic.csv 中按信号月标记，后段 IC 从 2022 年 12 月末信号算起。returns.csv 与 benchmarks.csv 按收益实现月标记。前后段结果均属于已查看历史，修复后仍使用相同样本，禁止再称独立封存验证。


### 本地命令

首次恢复需要原研究的沪深指数快照。先执行 python -m scripts.ashare_indices --fetch（若已有则不重复），再执行下面的只读抓取。分片摘要固定，公共源若已滚动更新会报错，不可直接替换旧输入。SDK wheel 不进入核心依赖。历史网络故障留下的非完整 daily.parquet、valuation.parquet、tar 与备选 fundamentals.parquet 均未用于实验。

```powershell
$env:PYTHONPATH='.deps'
python -m scripts.cn_daily --fetch
python -m scripts.cn_financial --fetch
python -m scripts.cn_boundary
python -m scripts.cn_cap_check --fetch
python -m scripts.cn_gap --fetch
python -m scripts.cn_gap_hf --fetch
python -m pip download --no-deps --only-binary=:all: -d data/ashare/st baostock==0.9.4
python -m scripts.cn_st --fetch
```

已有本地档案，运行以下命令。研究和报告均生成新的实验目录。校验会核对源文件哈希，旧实验必须用对应版本复核。

```powershell
$env:PYTHONPATH='.deps'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m pytest -qs
python -m scripts.cn_study
python -m scripts.cn_study
python -m scripts.cn_verify experiments/<第一次ID> --replica experiments/<第二次ID>
python -m scripts.cn_report experiments/<第一次ID>
```
