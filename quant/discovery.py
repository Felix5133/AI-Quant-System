"""One frozen factor template per call, fit only on completed training bars."""
import numpy as np
import pandas as pd

from .factors import forward


_RULES = {
    "momentum": ("0.5 * (ret_12h + ret_48h)",
                 "信息吸收缓慢时多尺度收益可能延续，方向反转时容易失效。"),
    "volume_reversal": ("-ret_6h * volume / mean_24h(volume)",
                        "放量冲击后的流动性恢复可能带来反转，持续信息流会削弱反转。"),
    "funding": ("-last_settled_funding(max_age=7h)",
                "高费率可能对应拥挤交易，单边趋势可能使价格风险超过资金费。"),
    "breakout": ("log(close / prior_mean_24h(close)) / prior_std_24h(log_return)",
                 "波动调整后的价格偏离可能伴随趋势形成，跳跃与假突破会干扰判断。"),
}
FAMILIES = tuple(_RULES)
VERSION = "hourly-v1"


def factor(bars, spec):
    idx = bars.index
    if (spec["version"] != VERSION or spec["name"] not in FAMILIES
            or not isinstance(idx, pd.DatetimeIndex) or str(idx.tz) != "UTC"
            or idx.empty or not idx.equals(idx.floor("h"))
            or not (idx[1:] - idx[:-1] == pd.Timedelta(hours=1)).all()):
        raise ValueError("unknown template or invalid hourly UTC grid")
    name = spec["name"]
    c = bars.close
    if not np.isfinite(c).all() or (c <= 0).any():
        raise ValueError("invalid close")
    if name == "momentum":
        score = (c/c.shift(12) + c/c.shift(48))/2 - 1
    elif name == "volume_reversal":
        volume = bars.volume
        if not np.isfinite(volume).all() or (volume < 0).any():
            raise ValueError("invalid volume")
        avg = volume.rolling(24).mean()
        score = (1-c/c.shift(6))*volume/avg.where(avg > 0)
    elif name == "funding":
        rates = bars.funding.dropna()
        if not rates.index.equals(idx[idx.hour%8 == 0]) or not np.isfinite(rates).all():
            raise ValueError("invalid funding grid")
        score = -bars.funding.ffill(limit=7)
    else:
        prior = c.shift(1)
        vol = np.log(prior).diff().rolling(24).std()
        score = np.log(c/prior.rolling(24).mean())/vol.where(vol > 1e-12)
    if np.isinf(score).any():
        raise ValueError("nonfinite factor")
    return score.rename(name)


def discover(train, name):
    if name not in FAMILIES or len(train) < 24*28:
        raise ValueError("unsupported family or short training history")
    cutoff = train.index[-1] + pd.Timedelta(hours=1) - pd.DateOffset(months=3)
    fit = train.loc[cutoff:].iloc[:-24]
    if not np.isfinite(fit.open).all() or (fit.open <= 0).any():
        raise ValueError("invalid training price")
    spec = dict(name=name, version=VERSION)
    scores = factor(fit, spec)
    pairs = pd.DataFrame(dict(x=scores, y=forward(fit, 6)))
    pairs = pairs.loc[pairs.index.hour%6 == 0].dropna()
    if len(pairs) < 80 or pairs.nunique().min() < 2:
        raise ValueError("insufficient variation or sample")
    ic = float(pairs.x.corr(pairs.y))
    if not np.isfinite(ic):
        raise ValueError("undefined training IC")
    lower, upper = pairs.x.quantile([.25, .75])
    formula, rationale = _RULES[name]
    return dict(**spec, formula=formula, rationale=rationale, ic=ic,
                direction=int(np.sign(ic)), lower=float(lower), upper=float(upper),
                observations=len(pairs), first_signal=str(pairs.index[0]),
                last_label=str(pairs.index[-1]+pd.Timedelta(hours=8)),
                horizon_hours=6, deployable=False)


def generate(bars, spec):
    x = factor(bars, spec)
    direction, low, high = spec["direction"], spec["lower"], spec["upper"]
    if direction not in (-1, 0, 1) or not np.isfinite([low, high]).all() or low > high:
        raise ValueError("invalid frozen parameters")
    signal = direction*((x > high).astype(int) - (x < low).astype(int))
    return signal.where(x.index.hour%6 == 0).ffill(limit=5).fillna(0).astype("int8")
