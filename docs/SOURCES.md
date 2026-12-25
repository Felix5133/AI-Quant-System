# 一手资料与取舍

2026-12-17 通过本机 Edge 辅助功能核对 [WaveKing 原文](https://x.com/waveking1314/status/2131802302554206231)。普通网页工具未能打开。见到提示词与 Python 示例，未核实配套独立代码仓库。文章的模型能力、延迟和收益说法没有在本项目复现。

- [Lopez-Lira 与 Tang](https://arxiv.org/abs/2304.07619) 研究新闻与股票收益，不能外推为永续合约预测证据。[Cont 等](https://arxiv.org/abs/1011.6402) 研究订单簿事件，需要盘口，当前 OHLCV 不足。
- [Harvey、Liu 与 Zhu](https://www.nber.org/papers/w20592) 指出大规模检验问题。原文提到提高门槛和记录次数。本系统不采用固定 t 值或单次 70/30 晋级。[DSR](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf) 与 [PBO](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf) 需要可审计的搜索历史、可比的收益矩阵与足够样本。未估计。
- [Newey-West](https://www.nber.org/papers/t0055) 用于后续依赖稳健推断。[TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) 供参考，当前显式纳入成交延迟和标签期限。[Gu 等](https://www.nber.org/papers/w25398) 作为后续模型比较参考。
- [Binance 官方归档](https://github.com/binance/binance-public-data) 提供数据格式及校验依据。[DuckDB](https://duckdb.org/docs/current/guides/file_formats/query_parquet) 本地 1.4.3 和 Python 3.10.4 已实测。参考 [Alphalens](https://github.com/quantopian/alphalens/blob/master/alphalens/performance.py) 的因子诊断思路，两标的不足以支持丰富的截面分层。
- [Qlib](https://github.com/microsoft/qlib) 为 MIT，文档列出 Python 3.10，[发布页](https://github.com/microsoft/qlib/releases) 可见 v0.9.8，未验证与本地 NumPy 组合。暂不引入整套训练框架。[LEAN](https://github.com/QuantConnect/Lean) 为 Apache-2.0，[提交历史](https://github.com/QuantConnect/Lean/commits) 显示 12 月仍有更新。涉及 C# 运行环境，未实测 Python 桥接。其他候选库在对应阶段再核查。

## 独立验证与模型基线

- [订单事件](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/user-data-streams/Event-Order-Update) 供状态建模参考。[清除式切分](https://github.com/hudson-and-thames/mlfinlab/blob/master/mlfinlab/cross_validation/cross_validation.py) 用于审查时间边界。
- [BY](https://doi.org/10.1214/aos/1013699998) 与 [依赖样本重采样](https://doi.org/10.1214/aos/1176347265) 补充上文 HAC、DSR 和 PBO。
- [模型防泄漏](https://scikit-learn.org/stable/common_pitfalls.html)、[LightGBM 参数](https://lightgbm.readthedocs.io/en/stable/Parameters.html) 与 [XGBoost 参数](https://xgboost.readthedocs.io/en/stable/parameter.html) 用于固定模型配置。
- [本地账户](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.localaccounts/new-localuser) 和 [受保护目录创建](https://learn.microsoft.com/en-us/dotnet/api/system.io.filesystemaclextensions.createdirectory) 用于独立预配。

## 优化、组合和风险

[自动研究框架论文](https://arxiv.org/abs/2505.15155) 供角色拆分参考。[贝叶斯优化](https://papers.nips.cc/paper_files/paper/2012/hash/05311655a15b75fab86956663e1819cd-Abstract.html) 与 [高斯过程接口](https://scikit-learn.org/stable/api/sklearn.gaussian_process.html) 用于有限空间搜索。组合参考 [HRP](https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=2708678)、[CVaR](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf) 和 [Cvxportfolio](https://www.cvxportfolio.com/en/1.3.1/_static/cvx_portfolio.pdf)。[线程锁](https://docs.python.org/3.10/library/threading.html) 用于离线原子占额。[模拟交易文档](https://www.quantconnect.com/docs/v2/writing-algorithms/reality-modeling/brokerages/supported-models/quantconnect-paper-trading) 供成交假设核查。具体阈值由本轮自行设定，未按用户账户校准。

## 连续模拟及研究任务

[Binance 官方归档校验](https://github.com/binance/binance-public-data#checksum) 和 [USD-M 行情连接](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/Connect) 用于核对公开数据源。[加密货币共同风险因子](https://www.nber.org/papers/w25882)、[成交量与序列相关](https://www.nber.org/papers/w4193) 和 [永续合约定价](https://arxiv.org/abs/2310.11771) 仅作为研究动机。具体模板与阈值为本项目研究假设。
