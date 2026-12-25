# Phase 1 基准信号

研究对象为 BTCUSDT、ETHUSDT 的 USD-M 永续。输入必须是连续、已收盘的 UTC 15m、1h 或 4h K 线。令 C 为收盘价，D 为 24 小时内的 K 线数。均线和总体标准差均包含当前收盘价。信号是方向，每根 K 线收盘后重算一次，目标持有到下一次调仓。成交时点由回测引擎决定。

|策略|因子与目标方向|经济假设、风险与失效条件|
|---|---|---|
|buy_hold|始终 +1|同一永续合约的多头市场暴露，承担下跌和正资金费风险。|
|momentum|momentum_24h = C(t)/C(t−D) − 1，取符号|信息逐步反映到价格时可能形成延续，震荡或反转会导致频繁亏损。|
|mean_reversion|zscore_24h = (C − MA(D))/std(D)，绝对值至少为 1 时取反向符号，否则空仓|短期流动性冲击可能消退，持续趋势中逆势风险较高。|
|trend_following|trend_12h_48h = MA(D/2)/MA(2D) − 1，取符号|用不同平滑速度捕捉持续趋势，拐点滞后，可能与动量重复。|
|funding_rate|funding_last 为最近已结算费率，取反向符号|假设拥挤方向和资金费具有持续性。裸方向价格波动可能超过收到的资金费，费率也可反转。|

窗口未满、标准差为零导致因子不可计算时，对应策略空仓。资金费只在结算所在 K 线收盘后使用，满 8 小时失效，不回填早期缺失值。这里假设费率此时已公布，历史归档没有提供逐条接收时间。费率信号和结算现金流分离。因子前向延用值不参与费用扣算。

动量假设参考 [Moskowitz、Ooi 与 Pedersen 的时间序列动量论文](https://www.aqr.com/Insights/Research/Journal-Article/Time-Series-Momentum)。反转假设参考 [Nagel 对流动性供给的研究](https://www.nber.org/papers/w17653)。费率符号参考 [Binance Futures 说明](https://www.binance.com/en/blog/futures/8534557745009080271)。上述时窗和阈值是本项目固定的工程基线，引用研究没有验证这些数字在本市场的收益。
