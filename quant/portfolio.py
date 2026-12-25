"""Research allocations from past net sleeve returns. Uninvested cash earns zero."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import linprog, minimize
from scipy.sparse import csr_matrix, eye, hstack
from scipy.spatial.distance import squareform


METHODS = ("equal", "inverse_vol", "risk_parity", "min_variance", "hrp",
           "mean_variance", "max_diversification", "cvar", "kelly")


def _check(frame):
    if (frame.empty or not frame.index.is_monotonic_increasing or not frame.index.is_unique
            or not frame.columns.is_unique or not np.isfinite(frame.to_numpy(float)).all()):
        raise ValueError("require finite ordered panel with unique labels")


def _hrp(cov):
    vol = np.sqrt(cov.diagonal())
    distance = np.sqrt(np.clip((1 - cov / np.outer(vol, vol)) / 2, 0, 1))
    np.fill_diagonal(distance, 0)
    order = leaves_list(linkage(squareform(distance), method="single"))
    weights = np.ones(len(cov))

    def variance(ids):
        inv = 1 / cov.diagonal()[ids]
        w = inv / inv.sum()
        return w @ cov[np.ix_(ids, ids)] @ w

    def split(ids):
        if len(ids) < 2:
            return
        left, right = np.split(ids, [len(ids)//2])
        a, b = variance(left), variance(right)
        weights[left] *= b / (a+b)
        weights[right] *= a / (a+b)
        split(left)
        split(right)

    split(order)
    return weights


def _cap(raw, cap):
    """Redistribute overflow in proportion to remaining uncapped scores."""
    result = np.zeros(len(raw))
    free = raw > 0
    while free.any():
        result[free] = raw[free] / raw[free].sum() * (1 - result[~free].sum())
        over = result > cap
        if not over.any():
            break
        result[over] = cap
        free[over] = False
    return result


def _cvar(x, cap):
    # Rockafellar-Uryasev LP: allocation, VaR threshold, per-scenario excess losses.
    n, k = x.shape
    losses = hstack([csr_matrix(-x), -np.ones((n, 1)), -eye(n)])
    result = linprog(np.r_[np.zeros(k), 1., np.full(n, 1/(.05*n))],
                     A_ub=losses, b_ub=np.zeros(n), A_eq=[np.r_[np.ones(k), 0., np.zeros(n)]],
                     b_eq=[1.], bounds=[(0, cap)]*k + [(None, None)] + [(0, None)]*n,
                     method="highs", options={"time_limit": 10.})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[:k]


def allocate(history, method, *, cap=.35, budgets=None):
    """Long-only, no leverage. Caller must end history before allocation time.

    Risk budgets target normalized Euler contributions subject to the cap.
    Kelly may hold extra cash. Other methods target full investment if feasible.
    """
    _check(history)
    if (method not in METHODS or len(history) < 24 or not 0 < cap <= 1
            or (history <= -1).any().any()):
        raise ValueError("invalid method, history, capital loss or concentration cap")
    if budgets is not None and (method != "risk_parity" or not budgets.index.equals(history.columns)
                                or not np.isfinite(budgets).all() or budgets.min() <= 0):
        raise ValueError("expect aligned positive risk budgets")
    active = history.std() > 1e-12
    result = pd.Series(0., index=history.columns)
    x = history.loc[:, active].to_numpy(float)
    k = x.shape[1]
    if k == 0:
        return result
    if k*cap <= 1 and method != "kelly":
        result[active] = cap
        return result
    sample = np.atleast_2d(np.cov(x.T))
    cov = .95*sample + .05*np.diag(sample.diagonal())
    vol = np.sqrt(cov.diagonal())
    if method == "equal":
        w = np.full(k, 1/k)
    elif method == "inverse_vol":
        w = _cap(1/vol, cap)
    elif method == "hrp":
        w = _cap(_hrp(cov), cap)
    elif method == "cvar":
        w = _cvar(x, cap)
    else:
        target = np.ones(k) if budgets is None else budgets[active].to_numpy(float)
        target /= target.sum()
        mean = x.mean(axis=0)

        def objective(weights):
            variance = weights @ cov @ weights
            if method == "risk_parity":
                error = weights * (cov @ weights) / variance - target
                return error @ error
            if method == "max_diversification":
                return -(weights @ vol) / np.sqrt(variance)
            if method == "mean_variance":
                return (5*variance - weights @ mean) / vol.mean()
            if method == "kelly":
                return -np.log1p(x @ weights).mean() / vol.mean()
            return variance / cov.diagonal().mean()

        opt = minimize(objective, _cap(np.sqrt(target)/vol, cap), method="SLSQP",
                       bounds=[(0, cap)]*k, options={"maxiter": 300, "ftol": 1e-11},
                       constraints={"type": "ineq" if method == "kelly" else "eq",
                                    "fun": lambda v: 1-v.sum()})
        if not opt.success:
            raise RuntimeError(opt.message)
        w = opt.x
    if (not np.isfinite(w).all() or w.min() < -1e-8 or w.max() > cap+1e-8
            or w.sum() > 1+1e-8 or (method != "kelly" and w.sum() < 1-1e-8)):
        raise RuntimeError("invalid portfolio solution")
    result[active] = np.clip(w, 0, cap) / max(1., np.clip(w, 0, cap).sum())
    return result


def regimes(bars):
    """Hourly diagnosis at bar open, using the preceding five days only."""
    _check(bars[["close", "volume"]])
    if (not isinstance(bars.index, pd.DatetimeIndex) or str(bars.index.tz) != "UTC"
            or not (bars.index[1:] - bars.index[:-1] == pd.Timedelta("1h")).all()
            or (bars.close <= 0).any() or (bars.volume < 0).any()):
        raise ValueError("need regular UTC hourly bars")
    price = bars.close.shift()
    volume = bars.volume.shift()
    logret = np.log(price).diff()
    move = logret.rolling(24).sum()
    vol = logret.rolling(24).std()*np.sqrt(24)
    typical = vol.shift().rolling(96).median()
    state = pd.Series("sideways", index=bars.index, name="regime")
    state[move > vol] = "bull"
    state[move < -vol] = "bear"
    state[vol > 1.5*typical] = "high_vol"
    state[volume < .25*volume.shift().rolling(96).median()] = "low_liquidity"
    return state.where(typical.notna(), "warmup")


def attribution(returns, factors):
    """OLS with zero cash rate. Ex post description only."""
    _check(factors)
    if (not returns.index.equals(factors.index) or not np.isfinite(returns).all()
            or len(factors) <= factors.shape[1]+1
            or not all(isinstance(name, str) for name in factors)):
        raise ValueError("misaligned or inadequate regression data")
    x = np.column_stack([np.ones(len(factors)), factors.to_numpy(float)])
    y = returns.to_numpy(float)
    coeff, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("dependent risk factors")
    residual = y - x @ coeff
    variation = np.sum((y-y.mean())**2)
    return dict(alpha_per_bar=float(coeff[0]), betas=dict(zip(factors.columns, coeff[1:].tolist())),
                r_squared=float(1 - residual @ residual / variation) if np.ptp(y) else None,
                observations=len(y))
