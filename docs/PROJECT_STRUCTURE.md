# 项目结构

- quant/data.py 负责归档与快照。data/raw 和 data/processed 存本地输入。
- quant/signals.py 计算特征与方向。engine.py 负责账本。research.py 运行批次。audit.py 独立查账。factors.py 做因子诊断和压力测试。splits.py 生成时间切片。
- experiments/<UUID>/ 存请求、结果、完整或失败标记。原始数据、生成结果及依赖不纳入 Git。
- quant/validation.py 编排研究回放，events.py 处理事件，statistics.py 计算矩阵诊断，models.py 对比可选模型。
- scripts/Provision-QuantVerifier.ps1 为独立管理员预配入口，quant/holdout.py 为验证端入口。私有数据不存放在工作区。
- quant/workflow.py 管理批次、输入校验、策略导出和报告，optimize.py 在训练区搜索。
- quant/portfolio.py 实现组合、状态与归因，allocation.py 处理资金调拨回放，risk.py 处理限额和内存模拟订单，monitor.py 核账并生成离线 HTML、漂移诊断和合成演练记录。
- tests/ 为合成与失败路径测试。docs/LOGS/ 为实际验证记录。[SPEC 索引](SPEC/INDEX.md) 维护设计状态。
- quant/history.py 校验 16 个月归档。stream.py 只读观察公开行情，paper.py 负责本地逐时模拟和恢复，station.py 运行六组基准及独立核账，paper_report.py 输出监控页面。
- quant/discovery.py 从历史训练窗生成四类因子规则。supervisor.py 调度冻结、独立验证、逐月状态管理和风险回放。research_report.py 复核决策和账本，生成研究审计页面。
- scripts/ashare_size.py、ashare_indices.py、ashare_etfs.py 分别读取 A 股学术组合、指数及 ETF 快照。scripts/ashare.py 做固定口径验证，ashare_report.py 生成本地报告。原始输入位于 data/ashare/，输出沿用 experiments/。
- scripts/cn_daily.py、cn_financial.py 和 cn_st.py 归档个股日线、财报、股本与退市票历史行情。cn_gap.py、cn_gap_hf.py、cn_rename.py 处理断档、ST 警示及改码。cn_boundary.py、cn_cap_check.py 归档交叉核验源。仅使用 data/ashare/ 中的公开研究快照。
- scripts/cn_universe.py、cn_selection.py 形成时点股票池与四因子评分。cn_execution.py 按交易日模拟现金和成交。cn_study.py 登记固定比较，cn_verify.py 独立核对历史信息和账本，cn_report.py 生成离线分期报告。输出存入独立 experiments/ 子目录。详见[个股规格](CN_SELECTION.md)。

## 第二轮沪深研究

- scripts/cn_quarter.py、cn_industry.py、cn_extension.py 分别补充季度财务、历史行业和 2026 年前三季行情及股本。数据仍在 data/ashare/，行业大类映射见 cn_industry.GROUPS。
- scripts/cn_rebuild.py 还原首轮面板，cn_window.py 合并时间窗口并逐日复算持仓，cn_relative.py 处理滚动利润、行业内排序与目标权重，cn_round2.py 运行固定比较。scripts/round2_audit.py 复核产物，round2_report.py 提供离线分期图表。入口见[复现指南](CN_ROUND2_RUN.md)。

## 第三轮沪深研究

- scripts/r3_market、r3_filings、r3_sector、r3_execution、r3_study 各 Python 模块负责增量行情、财报、行业、开盘现金预留和固定对照。原始快照保存在 data/ashare，历史股本修正仅在读取时进行。
- scripts/r3_audit.py 独立复算日账、时点、目标、基准和检验。scripts/r3_report.py 输出离线报告、行业偏离和换股敏感性。scripts/r3_check_sources.py 独立复核股本与两份报告。tests/test_r3_*.py 覆盖相关边界。见[复现指南](CN_ROUND3_RUN.md)。

## 第四轮沪深归因

scripts/r4_attribution.py 读取既有持仓目标和日账分解选股、实现差异与费用。r4_ic.py 和 r4_risk.py 分别负责行业内秩相关和滚动市场敏感度。r4_report.py 核对双跑并生成离线分月图表。测试为 tests/test_r4_*.py。见[复现指南](CN_ROUND4_RUN.md)。
scripts/r4_open.py 另核对调仓首日的隔夜与现金影响。

## 第五轮沪深盘中诊断

scripts/r5_bars.py 校验独立五分钟档案，r5_pending.py 复原余量，r5_study.py 评估首日，r5_liquidity.py 分析偏秩相关。tests/test_r5_*.py 覆盖边界。

## 第六轮因子增删

scripts/r6_growth.py、r6_momentum.py、r6_dividend.py 分别提供盈利增长、中期动量和历史股息率。data/ashare/r6_dividend 仅缓存公开实施分红记录。scripts/r6_study.py 负责固定组合回放，r6_audit.py 独立核对，r6_report.py 输出图表和逐年剔除结果，r6_bridge.py 分解收益差。tests/test_r6_*.py 覆盖时点、持仓和核对逻辑。[复现入口](CN_ROUND6_RUN.md)

## 第七轮精简
scripts/r7_prune.py 按阈值逐项回放。scripts/r7_light.py 校验两份产物并按需读取评分列，scripts/r7_speed.py 测量内存评分耗时。tests/test_r7_prune.py 覆盖阈值、恢复和一致性。[运行指南](CN_ROUND7_RUN.md)

## 第八轮目标生成与稳定性
scripts/r8_review.py 核对目标并诊断年度敏感性。tests/test_r8_review.py 覆盖持仓缓冲、输入校验和逐年复合。[复现](CN_ROUND8_RUN.md)

## 第九轮费用归因
scripts/r9_cost.py 复核双倍摩擦、最低佣金与路径影响，tests/test_r9_cost.py 验证归因和异常输入。[复现](CN_ROUND9_RUN.md)

## 第十轮最低佣金
scripts/r10_minimum.py 分解选股目标变化与分批成交的费用。tests/test_r10_minimum.py 验证信号归属、拒单及分批。[复现](CN_ROUND10_RUN.md)

## 第十一轮加仓研究
scripts/r11_buy.py 逐月回放并核对库存，tests/test_r11_buy.py 验证金额与股数边界。[复现](CN_ROUND11_RUN.md)

## 第十二轮压力和行业验证
scripts/r12_stress.py 逐月重算压力持仓与逐日行业偏离，scripts/r12_pairs.py 计算配对不确定性。tests/test_r12_stress.py 验证时点、库存输入与配对。[复现](CN_ROUND12_RUN.md)

## 第十三轮小档建仓
scripts/r13_offline.py 是第三轮撮合的独立观测副本，r13_queue.py 分配预留现金，r13_study.py 对照八路回放，r13_audit.py 复核成交及金额覆盖。tests/test_r13_queue.py 验证源码差异、预留与时间边界。[复现](CN_ROUND13_RUN.md)

## 第十四轮资金周转
scripts/r14_cash.py 回放前收余款补买与每日资金来源，scripts/r14_report.py 汇总首月及后续月份并估计收益差区间，tests/test_r14_cash.py 覆盖整手、费用和现金时点。[报告](CN_ROUND14_RUN.md)

## 第十五轮回撤诊断
scripts/r15_drawdown.py 核算峰谷归因、状态与模拟持仓损益，scripts/r15_plot.py 绘制恢复路径。tests/test_r15_drawdown.py 验证时点、月中权重与零碎股现金。[报告](CN_ROUND15_RUN.md)

## 第十六轮新增因子
scripts/r16_add.py 按行业评估并逐项加入反转、低最大涨幅与账面市值比，scripts/r16_audit.py 独立核对时点及费用，tests/test_r16_add.py 验证停牌、未来扰动、权重和 IC。[报告](CN_ROUND16_RUN.md)

## 第十七轮财报时点
scripts/r17_book.py 回放单期净资产，r17_review.py 独立匹配及复核最新有效期，r17_reference.py 保存固定版本估值供诊断，r17_compare.py 在回测完成后对照估值。tests/test_r17_book.py 和 tests/test_r17_review.py 验证时间边界、回退和行业内比较。[报告](CN_ROUND17_RUN.md)

## 第十八轮技术因子
scripts/r18_tech.py 计算四项技术信号并回放，scripts/r18_audit.py 重算信号及核账，tests/test_r18_tech.py 验证时间边界、窗口与方向。[报告](CN_ROUND18_RUN.md)

## 第十九轮风险过滤
scripts/r19_risk.py 计算信号和回测，r19_filter.py 行业内排除与补位，r19_tail.py 尾部区块抽样，r19_audit.py 独立核验，r19_years.py 年度拆解。tests/test_r19_*.py 覆盖时间边界、留仓、尾部统计。[报告](CN_ROUND19_RUN.md)

## 第二十轮新仓过滤
scripts/r20_entry.py 重放，r20_plans.py 行业过滤和留仓，r20_positions.py 实际持仓重建，r20_pairs.py 配对，r20_audit.py 核账，r20_prefix.py 截断检验。tests/test_r20_*.py 覆盖选股、持仓和配对。[报告](CN_ROUND20_RUN.md)

## 第二十一轮等强度过滤
scripts/r21_match.py 重放与配对，r21_rank.py 行业预算排序，r21_check.py 复核豁免、席位和排除名单，r21_audit.py 核账。tests/test_r21_rank.py 验证预算、缺失和持仓差异。[报告](CN_ROUND21_RUN.md)

## 第二十二轮留仓缓冲
scripts/r22_buffer.py 回放，r22_plan.py 选股，r22_pairs.py 配对抽样，r22_audit.py 核验，r22_drawdown.py 回撤诊断。tests/test_r22_*.py 覆盖留仓、换手与恢复日。[报告](CN_ROUND22_RUN.md)

## 第二十三轮账面市值比
scripts/cn_book_price.py 计算因子，scripts/cn_factor_replay.py 为大档四版离线模拟入口，scripts/r23_audit.py 独立复算。tests/test_cn_book_price.py 覆盖时点、数据质量与旧版一致性。[报告](CN_ROUND23_RUN.md)

## 第二十四轮估值权重
scripts/r24_weights.py 评分，r24_style.py 回放，r24_exposure.py 重建实际持仓风格，r24_review.py 目标与容限复核，r24_audit.py 独立核账，r24_beta.py 事后回归。tests/test_r24_*.py 覆盖评分、暴露、选择及回归。[报告](CN_ROUND24_RUN.md)
