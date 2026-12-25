# 独立账户封存规程

## 边界

当前暂缓创建验证账户。2024-01 至 2025-04 已用于研究，2026-12 已通过公开行情观察。保管人必须按所有已见时间填报 research_end，本轮至少为 2026-12。程序也明确拒绝把 2026-12 当作封存月。后续实时观察须继续更新已见月记录。

仅 Windows 本机普通账户 QuantVerifier 可执行。管理员预配 C:\ProgramData\QuantVerifier，根目录禁继承，所有者及允许访问的主体只限本机 QuantVerifier、SYSTEM 和 Administrators。输入不得为重解析点。研究端无读取、写入、执行验证任务或取得该账户凭据的权限。验证账户、系统管理员、操作系统、归档交付人及审批流程均属于信任边界。机器管理员若也是研究员，应改用其没有管理员权限的独立主机。

只从受保护的已审查安装运行，Python、依赖、项目安装和工作目录均不可由研究端写入。使用非编辑式安装和 Python 隔离模式，禁止在共享源码目录运行。仅当正向身份、ACL、研究端拒绝访问、并发和故障恢复均在独立测试环境通过后，才可另行批准首次真实封存。自动化合成测试不会验证实际 ACL。

## 操作顺序

预配由独立管理员在受信主机使用 PowerShell 7.2 以上完成。先审查脚本，在项目根目录执行 `./scripts/Provision-QuantVerifier.ps1 -WhatIf`，确认路径及账户均未占用，再在管理员环境去掉 -WhatIf。由独立保管人交互设置唯一密码，禁止交给研究端。脚本先建禁用用户，私有 ACL 核验成功后启用。中断时由管理员检查残留状态，禁止覆盖既有目录。管理员须验证专用用户可以登录、隔离安装可执行、研究用户无法枚举及读写目录，并在独立演练环境使用合成数据完成正向消费。此处未完成实际预配。

1. 独立保管人审核候选策略、完整试验历史、审批材料及此前所有已见数据。确定最后一个已见月 research_end，最低为 2025-04。所有标的共用此上界。封存月必须更晚且从未在研究中打开，禁止在研究端下载或检查。历史研究范围扩展后，若与封存月相交，立即废弃该批。程序无法发现未披露的研究记录。
2. 可信交付方独立确认来源、品种、月份及 SHA256。文件采用项目快照格式，UTC 整月 1h 的 DatetimeIndex，列依次为 open、high、low、close、volume、funding。每 8 小时一笔资金费，其余为空。文件本身不包含交易对标签，交付方必须核验品种。仅接受可靠来源的 Parquet。
3. 验证员独立输入已批准的冻结参数。以下为 PowerShell 模板，变量应来自私有审批记录，不接受研究端脚本或参数注入。

```powershell
python -I -m quant.holdout freeze --strategy $strategy --symbol $symbol --month $month --research_end $lastSeen --digest $sha256 --min_excess $minExcess --max_loss $maxDrawdown
```

4. 核对私有 freeze.json 与批准材料一致。策略限 momentum、mean_reversion、trend_following、funding_rate，品种限 BTCUSDT 和 ETHUSDT。模型为固定规则，参数随源码摘要冻结。基准 buy_hold，成本遵循研究协议。min_excess 是相对基准的最低净收益差，max_loss 是最大允许回撤幅度，均以小数输入。必须至少有一笔完整交易。当前只验证这些工程条件，不能推断统计显著性。
5. 确认封存月结束，数据已安全交付为私有目录下的 bars.parquet。独立验证员在私有环境执行一次 `python -I -m quant.holdout consume`。不要将原始文件或运行日志返回研究端。由人工审核私有 result.json，最多传递是否满足条件。deployable 永远为 false。

## 故障与撤销

程序在读取数据前独占新建 consumed.json 并同步写入。并发者无法重复取得同一槽位。读取失败后保留 failed 结果。进程中断时，即使凭据为空或结果残缺也视为已消费。发现异常后停用验证账户，保留整个私有目录并独立审计，禁止重试、删除凭据或恢复旧快照。当前只有一个消费槽，不支持自动换批。普通文件不防管理员回滚、磁盘故障或账户失陷，生产运行需独立保全消费记录。不要在真实私有目录里执行演练。

参考 [WindowsIdentity.GetCurrent](https://learn.microsoft.com/en-us/dotnet/api/system.security.principal.windowsidentity.getcurrent)、[Get-Acl](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.security/get-acl)、[Python 隔离模式](https://docs.python.org/3/using/cmdline.html#cmdoption-I) 和 [文件同步](https://docs.python.org/3/library/os.html#os.fsync)。
