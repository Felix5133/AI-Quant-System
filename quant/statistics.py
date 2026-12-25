"""Exploratory diagnostics for one predeclared family of aligned net returns.

All ratios are per bar, zero risk-free rate. Neither global search counts nor
trial independence can be inferred from this matrix. No deployment decisions.
"""
from itertools import combinations
from math import erfc, exp, sqrt
from statistics import NormalDist

import numpy as np


def hac_se(x, lags):
    """Bartlett Newey-West SE of the sample mean, no small-sample correction."""
    if not 0 <= lags < len(x):
        raise ValueError("invalid HAC lag")
    residual = x - x.mean()
    total = residual @ residual
    for k in range(1, lags + 1):
        total += 2 * (1 - k / (lags + 1)) * (residual[k:] @ residual[:-k])
    return sqrt(max(total, 0)) / len(x)


def _bootstrap(x, length, draws, seed):
    """Moving blocks, shared draws across columns, percentile CI for means."""
    n = len(x)
    blocks, tail = divmod(n, length)
    rng = np.random.default_rng(seed)
    starts = rng.integers(n - length + 1, size=(draws, blocks + bool(tail)))
    cumulative = np.vstack([np.zeros(x.shape[1]), x.cumsum(axis=0)])
    ends = starts + length
    if tail:
        ends[:, -1] = starts[:, -1] + tail
    means = np.zeros((draws, x.shape[1]))
    for start, end in zip(starts.T, ends.T):
        means += cumulative[end] - cumulative[start]
    return np.quantile(means / n, [.025, .975], axis=0).T


def _sharpe(x):
    sd = x.std(axis=0, ddof=1)
    return np.divide(x.mean(axis=0), sd, out=np.full(x.shape[1], np.nan),
                     where=(np.ptp(x, axis=0) > 0) & (sd > 0))


def _pbo(x):
    """Six contiguous sections, 20 symmetric train/test assignments.

    Require all splits to be estimable. Equal IS winners get equal mass.
    A test midrank at or below the median counts as overfitting.
    """
    if x.shape[1] < 2 or len(x) < 24:
        return None
    blocks = np.array_split(np.arange(len(x)), 6)
    failures = []
    for subset in combinations(range(6), 3):
        train = np.zeros(len(x), dtype=bool)
        train[np.concatenate([blocks[i] for i in subset])] = True
        inside, outside = _sharpe(x[train]), _sharpe(x[~train])
        if (not np.isfinite([inside, outside]).all()
                or np.ptp(inside) == 0 or np.ptp(outside) == 0):
            return None
        winners = outside[inside == inside.max()]
        midranks = [1 + (outside < w).sum() + ((outside == w).sum() - 1)/2
                    for w in winners]
        failures.append(np.mean(np.asarray(midranks) <= (len(outside)+1)/2))
    return float(np.mean(failures))


def _threshold(sharpes):
    """Bailey and López de Prado's iid normal maximum approximation."""
    m = len(sharpes)
    if m < 2 or not np.isfinite(sharpes).all() or np.ptp(sharpes) == 0:
        return None
    gamma = 0.5772156649015329
    quantile = NormalDist().inv_cdf
    multiplier = (1 - gamma) * quantile(1 - 1/m) + gamma * quantile(1 - exp(-1)/m)
    return float(sharpes.std(ddof=1) * multiplier)


def _by(pvalues):
    """Benjamini-Yekutieli adjusted p-values under arbitrary dependence."""
    m = len(pvalues)
    scale = m * sum(1 / i for i in range(1, m + 1))
    adjusted = [None] * m
    bound = 1.
    order = sorted(range(m), key=lambda i: 1 if pvalues[i] is None else pvalues[i])
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        if pvalues[i] is not None:
            bound = min(bound, scale * pvalues[i] / rank)
            adjusted[i] = bound
    return adjusted


def evaluate(returns):
    """T x N chronological observations. Null indicates an undefined statistic."""
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or len(x) < 4 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("require finite T x N returns, T >= 4 and N >= 1")
    n, m = x.shape
    lags = int(4 * (n / 100) ** (2/9))
    length = round(n ** (1/3))
    draws, seed = 1000, 1729
    intervals = _bootstrap(x, length, draws, seed)
    sharpes = _sharpe(x)
    threshold = _threshold(sharpes)
    pbo = _pbo(x)
    columns = []
    for data, sr, ci in zip(x.T, sharpes, intervals):
        row = dict(sharpe_per_bar=None, psr=None, dsr=None, hac_se=None,
                   hac_p=None, bootstrap_mean_ci95=None)
        columns.append(row)
        if not np.isfinite(sr):
            continue
        se = hac_se(data, lags)
        row.update(sharpe_per_bar=float(sr), hac_se=se,
                   hac_p=erfc(abs(data.mean()) / (sqrt(2)*se)) if se else None,
                   bootstrap_mean_ci95=ci.tolist())
        z = (data - data.mean()) / data.std()
        variance = 1 - np.mean(z**3)*sr + (np.mean(z**4)-1)*sr**2/4
        if variance > 0:
            scale = sqrt((n - 1) / variance)
            row["psr"] = NormalDist().cdf(sr * scale)
            if threshold is not None:
                row["dsr"] = NormalDist().cdf((sr - threshold) * scale)
    for row, q in zip(columns, _by([r["hac_p"] for r in columns])):
        row["fdr_by"] = q
    return dict(observations=n, trials=m, columns=columns, hac_lags=lags,
                bootstrap_block=length, bootstrap_draws=draws, seed=seed,
                pbo=pbo, cscv_splits=20 if pbo is not None else 0,
                dsr_threshold=threshold, scope="matrix_only_diagnostic")
