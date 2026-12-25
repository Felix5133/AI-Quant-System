#Requires -Version 7.2
[CmdletBinding(SupportsShouldProcess)]
param()
$ErrorActionPreference = 'Stop'
$name = 'QuantVerifier'
$path = 'C:\ProgramData\QuantVerifier'
$principal = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if ((Get-LocalUser | Where-Object Name -eq $name) -or (Test-Path -LiteralPath $path)) {
    throw 'Account or vault already exists. Inspect manually. Refusing to reuse or reset.'
}
if (-not $PSCmdlet.ShouldProcess($path, "Create restricted local user $name and private vault")) { return }
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Administrator token required. No changes made.'
}
$secret = Read-Host 'Enter a unique password held only by the independent validator' -AsSecureString
try {
    $user = New-LocalUser -Name $name -Password $secret -Disabled -Description 'Offline holdout validation only'
} finally { $secret.Dispose() }
$admins = [Security.Principal.SecurityIdentifier]'S-1-5-32-544'
$system = [Security.Principal.SecurityIdentifier]'S-1-5-18'
$acl = [Security.AccessControl.DirectorySecurity]::new()
$acl.SetAccessRuleProtection($true,$false)
$acl.SetOwner($admins)
foreach ($sid in @($admins,$system,$user.SID)) {
    $rights = if ($sid -eq $user.SID) {'Modify'} else {'FullControl'}
    $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new(
        $sid,$rights,'ContainerInherit,ObjectInherit','None','Allow'))
}
[IO.FileSystemAclExtensions]::CreateDirectory($acl,$path) | Out-Null
$actual = Get-Acl -LiteralPath $path
if (-not $actual.AreAccessRulesProtected -or $actual.GetOwner([Security.Principal.SecurityIdentifier]) -ne $admins -or
    $actual.GetSecurityDescriptorSddlForm('Access') -ne $acl.GetSecurityDescriptorSddlForm('Access') -or
    (Get-Item -LiteralPath $path).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
    throw 'Unsafe vault. User left disabled.'
}
Enable-LocalUser -SID $user.SID
Write-Output 'Vault created. Verify isolation from the research account before loading data.'
