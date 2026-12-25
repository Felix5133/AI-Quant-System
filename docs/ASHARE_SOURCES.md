# A 股中小市值验证依据

## 研究对象

以沪深 300 为大盘对照，分别观察中证 500、中证 1000 的相对收益。以下为公开编制方案中的一般选样顺序，按过去一年日均成交金额衡量流动性，按过去一年日均总市值排序。定期调样另有缓冲规则，历史对照应使用当时公布的指数序列。

|风格代理|指数及编制方案|一般选样规则|对应 ETF 及基金披露|
|---|---|---|---|
|大盘|[沪深 300 · 000300](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000300_Index_Methodology_cn.pdf#page=3)|先去掉成交金额排名后半的证券，再取规模前 300 名|[华泰柏瑞 510300](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-03-31/510300_20260331_W6CZ.pdf#page=5)|
|中盘|[中证 500 · 000905](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000906_Index_Methodology_cn.pdf#page=2)|排除沪深 300 成分和规模前 300 名，再剔除成交金额后 20%，取规模前 500 名|[南方 510500](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-02-25/510500_20260225_QHSZ.pdf#page=1)|
|小盘|[中证 1000 · 000852](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/20231208175402-000852_Index_Methodology_cn.pdf#page=1)|排除中证 800 成分和规模前 300 名，再剔除成交金额后 20%，取规模前 1000 名|[南方 512100](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-03-31/512100_20260331_H7TX.pdf#page=5)|

## 交易假设与结论边界

- 境内股票 ETF 二级市场普通买卖实行 T+1。当日买入份额最早下一交易日卖出，一手 100 份，最小报价单位 0.001 元。收盘后形成的信号不能使用当日收盘价成交。[上交所 ETF 常见问题第 3、4 问](https://www.sse.com.cn/assortment/fund/etf/question/)
- 场内基金交易按佣金收取，不征收证券交易印花税。佣金及最低收费需按券商约定确认。未经核验的费用和滑点参数只可视为研究情景。[上交所基金投资指南](https://one.sse.com.cn/onething/jjtz/) [印花税法第三条](https://shanghai.chinatax.gov.cn/zcfw/zcfgk/yhs/202106/t458595.html)
- 价格指数、全收益指数和基金成交价格须分别标明。ETF 收益还受分红、折溢价和跟踪误差影响。若已用含分红复权收益，不能再将分红计入一次。指数相对收益只描述风格差异，不能据此推断全市场个股市值因子的独立预测力。
- Liu、Stambaugh 与 Yuan 构造中国股票因子时，为减少潜在壳价值的影响，排除了规模最小的 30% 企业。该选择与其样本及制度背景有关。进一步做个股研究时宜分别检验含微盘和排除微盘的结果，并控制行业、流动性、停牌与退市影响。[Size and Value in China 原文](https://faculty.wharton.upenn.edu/wp-content/uploads/2018/03/Size-and-Value-in-China.pdf#page=1)

## 数据与研究边界

- [明汯数据库](https://www.mingshiim.com/database) 的 [CH-3 月表](https://www.mingshiim.com/static/CH3_factors_monthly_202610.xlsx) 与 [规模价值组合月表](https://www.mingshiim.com/static/Size_Value_Six_Portifolio_202610.xlsx) 各 322 个月。直接使用发布方 SMB 列。另用同估值组内小减大，未把两组价差平均当成 SMB。未还原个股级成交和行业中性组合。月表快照按 SHA256 固定。各样本段分别用双侧 HAC、1000 次移动区块重采样和组内 BY 校正，各起点有重叠。
- 指数日线和 ETF 原始价格来自腾讯公开行情。[中证 500 示例](https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000905,day,2025-01-01,2026-11-30,600,qfq) 与 [ETF 示例](https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh510500,day,2024-12-01,2026-11-30,640,) 的分段请求及摘要保留在本地。三指数均为价格指数，2015-03-27 高低价异常，剔除高低字段，分析仅用收盘价。该日中证 500 经搜狐交叉核对收盘差约 0.005 点，其余未全面交叉核对。
- ETF 现金流来自 [510300](https://fundf10.eastmoney.com/fhsp_510300.html)、[510500](https://fundf10.eastmoney.com/fhsp_510500.html)、[512100](https://fundf10.eastmoney.com/fhsp_512100.html) 分红表。按 [510500 拆分公告](https://pdf.dfcfw.com/pdf/H2_AN202208291577764682_1.pdf) 和 [512100 合并公告](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2022-09-05/512100_20220905_1_UJdHwEYe.pdf) 在恢复交易时处理份额，比例分别为 1.14539 和 0.36555，碎份向上取整。512100 的 2022-09-02 停牌日不补交易。分红除息日计应收，发放日可用。只用按公司行动构造的再投资序列计算信号，现金账本按未复权价。
- 2019 年首个交易日起，三只基金各 10 万元、仅多头或空仓。日线从 2016-11-04 起每 6 个可交易日更新。动量取 12 日与 48 日收益之和为正，反转要求六日下跌且量高于 24 日均量，突破要求收盘相对前 24 日均价的对数偏离超过前 24 日对数收益标准差。成交量按份额变动调整。三种固定规则只检验日频迁移，不重训、不择优、不调用加密市场搜索额度。
- t 收盘后决策，t+2 可交易日开盘模拟，单日最多一笔。买入整百份，按前日成交手数的 0.1% 设容量，剩余资金在后续持有信号下继续尝试。开盘向不利方向相对除权参考价变动达到 9.9% 时不成交，仅为近似，未模拟盘口。每边佣金 3 bp、最低 5 元及每份 0.001 元摩擦，压力情景均翻倍。现金收益为零，期末按收盘价计值。年化夏普按实际交易日密度估算。ETF 九项相对持有的月收益差一组校正。历史数据均已见，非最终封存。
