"""Single-use Windows verifier. No paths, code or model objects from research."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow

from .engine import run
from .signals import signals


ROOT = Path(r"C:\ProgramData\QuantVerifier")
STRATEGIES = ("momentum", "mean_reversion", "trend_following", "funding_rate")


def _authorize():
    if sys.platform != "win32":
        raise PermissionError("Windows verifier required")
    script = r"""
    $ErrorActionPreference = 'Stop'
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $account = [Security.Principal.NTAccount]::new([Environment]::MachineName, 'QuantVerifier')
    $sid = $account.Translate([Security.Principal.SecurityIdentifier]).Value
    if ($id.User.Value -ne $sid -or $id.Groups.Value -contains 'S-1-5-32-544') {exit 2}
    $allowed = @($sid, 'S-1-5-18', 'S-1-5-32-544')
    $root = 'C:\ProgramData\QuantVerifier'
    foreach ($item in @($root, "$root\freeze.json", "$root\bars.parquet")) {
        if ($item -ne $root -and !(Test-Path -LiteralPath $item)) {continue}
        if ([IO.File]::GetAttributes($item) -band [IO.FileAttributes]::ReparsePoint) {exit 3}
        $acl = Get-Acl -LiteralPath $item
        if ($item -eq $root -and !$acl.AreAccessRulesProtected) {exit 4}
        if ($acl.GetOwner([Security.Principal.SecurityIdentifier]).Value -notin $allowed) {exit 5}
        $rules = $acl.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier])
        if ($rules.Count -eq 0) {exit 6}
        foreach ($rule in $rules) {
            if ($rule.AccessControlType -eq 'Allow' -and
                $rule.IdentityReference.Value -notin $allowed) {exit 7}
        }
    }
    exit 0
    """
    check = subprocess.run(
        [r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
         "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, timeout=15)
    if check.returncode or not sys.flags.isolated:
        raise PermissionError("private verifier required")


def _write_once(name, record):
    with (ROOT / name).open("xb") as out:
        out.write(json.dumps(record, sort_keys=True, allow_nan=False).encode())
        out.flush()
        os.fsync(out.fileno())


def _plan(strategy, symbol, month, research_end, digest, min_excess, max_loss):
    for value in (month, research_end):
        if not re.fullmatch(r"20\d{2}-(0[1-9]|1[0-2])", value):
            raise ValueError("invalid month")
    if (strategy not in STRATEGIES or symbol not in ("BTCUSDT", "ETHUSDT")
            or month <= research_end or research_end < "2025-04"
            or month == "2026-12"  # Public observation in the research environment.
            or not re.fullmatch("[a-f0-9]{64}", digest)
            or not math.isfinite(min_excess) or min_excess < 0 or not 0 < max_loss < 1):
        raise ValueError("invalid freeze")
    return dict(
        inputs=dict(strategy=strategy, symbol=symbol, month=month, research_end=research_end,
                    digest=digest, min_excess=min_excess, max_loss=max_loss),
        interval="1h", model="builtin-fixed", benchmark="buy_hold",
        costs=dict(fee_bps=5, spread_bps=1, slippage_bps=2),
        versions=[sys.version, np.__version__, pd.__version__, pyarrow.__version__],
        code={file: sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()
              for file in ("__init__.py", "holdout.py", "engine.py", "signals.py")})


def freeze(**inputs):
    _authorize()
    _write_once("freeze.json", _plan(**inputs))


def _evaluate(plan):
    params = plan["inputs"]
    raw = (ROOT / "bars.parquet").read_bytes()
    if sha256(raw).hexdigest() != params["digest"]:
        raise ValueError("snapshot changed")
    bars = pd.read_parquet(BytesIO(raw), engine="pyarrow")
    start = pd.Timestamp(params["month"] + "-01", tz="UTC")
    index = pd.date_range(start, start + pd.offsets.MonthBegin(), freq="1h", inclusive="left")
    if (not bars.index.equals(index)
            or list(bars.columns) != ["open", "high", "low", "close", "volume", "funding"]
            or not np.isfinite(bars.iloc[:, :5].to_numpy()).all()
            or (bars.volume < 0).any() or (bars.low <= 0).any()
            or (bars.low > bars[["open", "close"]].min(axis=1)).any()
            or (bars.high < bars[["open", "close"]].max(axis=1)).any()
            or not bars.funding.dropna().index.equals(index[::8])
            or not np.isfinite(bars.funding.dropna()).all()):
        raise ValueError("invalid snapshot")
    targets = signals(bars)
    _, candidate = run(bars, targets[params["strategy"]], **plan["costs"])
    _, baseline = run(bars, targets[plan["benchmark"]], **plan["costs"])
    return (candidate["trade_count"] > 0
            and candidate["total_return"] - baseline["total_return"] >= params["min_excess"]
            and candidate["max_drawdown"] >= -params["max_loss"])


def consume():
    _authorize()
    frozen = (ROOT / "freeze.json").read_bytes()
    plan = json.loads(frozen)
    if plan != _plan(**plan["inputs"]) or (ROOT / "result.json").exists():
        raise PermissionError("invalid state")
    receipt = dict(freeze_sha256=sha256(frozen).hexdigest(),
                   utc=datetime.now(timezone.utc).isoformat())
    _write_once("consumed.json", receipt)
    try:
        matched = _evaluate(plan)
    except Exception:
        _write_once("result.json", dict(**receipt, state="failed"))
        raise
    _write_once("result.json", dict(**receipt, state="finished",
                                    criteria_met=matched, deployable=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("consume")
    setup = actions.add_parser("freeze")
    for name in ("strategy", "symbol", "month", "research_end", "digest"):
        setup.add_argument("--" + name, required=True)
    for name in ("min_excess", "max_loss"):
        setup.add_argument("--" + name, type=float, required=True)
    args = vars(parser.parse_args())
    try:
        if args.pop("action") == "freeze":
            freeze(**args)
        else:
            consume()
    except Exception:
        sys.exit("Verifier refused or interrupted. Inspect private state.")
