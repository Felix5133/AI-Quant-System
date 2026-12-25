"""Bounded Bayesian search over declarative hourly strategies, research only."""
from copy import deepcopy
from itertools import product

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .engine import run
from .factors import forward
from .signals import features


BUDGET = 8
GAP = 24
WINDOW = 14 * 24
COSTS = dict(fee_bps=5, spread_bps=1, slippage_bps=2)
FAMILIES = (
    (("momentum_24h", "trend_12h_48h"), "信息扩散可能延续趋势，震荡期可能反复止损。"),
    (("zscore_24h", "funding_last"), "拥挤与短期冲击可能回归，强趋势下可能失效。"),
    (("momentum_24h", "zscore_24h", "trend_12h_48h", "funding_last"),
     "趋势与拥挤可能提供互补预测，相关因子和状态切换可能削弱效果。"),
)
SPACE = tuple(product(range(len(FAMILIES)), (1., 10., 100.), (0., 5., 10., 15.)))


def _next(used, scores):
    # Fixed warm starts, then maximize expected improvement over unseen templates.
    seeds = (0, 18, 35)
    if len(used) < len(seeds):
        return seeds[len(used)]
    remaining = sorted(set(range(len(SPACE))) - set(used))
    if not scores:
        return remaining[0]
    design = np.array([[*(int(f in FAMILIES[i][0]) for f in FAMILIES[-1][0]),
                        np.log10(alpha)/2, threshold/15]
                       for i, alpha, threshold in SPACE])
    gp = GaussianProcessRegressor(kernel=Matern(nu=2.5), optimizer=None,
                                  alpha=1e-6, normalize_y=True)
    gp.fit(design[list(scores)], list(scores.values()))
    mean, sd = gp.predict(design[remaining], return_std=True)
    gain = mean - max(scores.values())
    z = gain / np.maximum(sd, 1e-12)
    ei = gain * ndtr(z) + sd * np.exp(-.5*z*z) / np.sqrt(2*np.pi)
    return remaining[int(np.argmax(ei))]


def _generate(history, future, spec):
    """Fit before seeing the evaluation slice, with 24 fully unused hourly bars."""
    cols = spec["factors"]
    fit = history.iloc[:-GAP]
    x = features(fit)[cols].iloc[:-3].dropna()
    y = forward(fit, 1).loc[x.index]
    scaler = StandardScaler()
    model = Ridge(alpha=spec["alpha"], solver="svd").fit(scaler.fit_transform(x), y)
    test = features(pd.concat([history, future])).loc[future.index, cols]
    preds = model.predict(scaler.transform(test))
    if not np.isfinite(preds).all():
        raise ValueError("invalid prediction")
    signal = np.where(np.abs(preds) > spec["threshold_bps"]/10000, np.sign(preds), 0)
    weights = model.coef_ / scaler.scale_
    formula = dict(weights=dict(zip(cols, weights.tolist())),
                   intercept=float(model.intercept_ - weights @ scaler.mean_),
                   last_label=str(history.index[-GAP-1]), rows=len(x))
    return pd.Series(signal, index=future.index, dtype="int8", name="optimized"), formula


def optimize(history, test, record):
    """Register every evaluation synchronously. Logging failures abort the search."""
    idx = history.index.append(test.index)
    if (not isinstance(idx, pd.DatetimeIndex) or str(idx.tz) != "UTC"
            or len(history) < 56*24 or test.empty
            or not (idx[1:] - idx[:-1] == pd.Timedelta(hours=1)).all()):
        raise ValueError("need at least 56 days of contiguous UTC hourly history and adjacent test")
    used, scores, successful = [], {}, {}
    for trial in range(1, BUDGET+1):
        choice = _next(used, scores)
        used.append(choice)
        family, alpha, threshold = SPACE[choice]
        factors, rationale = FAMILIES[family]
        row = dict(trial=trial, factors=list(factors), alpha=alpha,
                   threshold_bps=threshold, rationale=rationale, costs=COSTS.copy(),
                   model="standardized_ridge", folds=[], score=None, status="failed")
        try:
            for end in (len(history)-GAP-WINDOW, len(history)-GAP):
                start = end-WINDOW
                val = history.iloc[start:end]
                target, formula = _generate(history.iloc[:start], val, row)
                _, metrics = run(val, target, **COSTS)
                row["folds"].append(dict(start=str(val.index[0]), end=str(val.index[-1]),
                                         formula=formula, metrics=metrics))
            # Penalize drawdown (engine reports it as a nonpositive fraction).
            folds = [f["metrics"] for f in row["folds"]]
            score = sum(m["total_return"] + .5*m["max_drawdown"] for m in folds)/len(folds)
            if not np.isfinite(score):
                raise ValueError("invalid score")
            row.update(score=score, status="ok")
            scores[choice] = score
            successful[choice] = row
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            row["error"] = type(exc).__name__
        except Exception as exc:
            row["error"] = type(exc).__name__
            raise
        finally:
            record(deepcopy(row))
    if not scores:
        raise ValueError("no successful trials")
    best = successful[max(scores, key=scores.get)]
    signal, formula = _generate(history, test, best)
    return signal, dict(**best, formula=formula, deployable=False)
