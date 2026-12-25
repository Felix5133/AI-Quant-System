"""Ex-post monthly decomposition with trailing, strictly lagged pool betas."""
import numpy as np
import pandas as pd


def analyze(monthly):
    """Use the preceding 36 months for OLS slopes. Residual includes costs and intercept."""
    dates = monthly.index
    if (not isinstance(dates, pd.DatetimeIndex) or dates.hasnans or len(dates) < 37
            or not (np.diff(dates.to_period("M").asi8) == 1).all()):
        raise ValueError("expected at least 37 consecutive monthly observations")
    rows = []
    for band in ("100-200", "200-500"):
        pool = monthly[band+"/pool"].to_numpy(dtype=float)
        for rule in ("timely", "retain"):
            net = monthly[band+"/"+rule].to_numpy(dtype=float)
            if not np.isfinite([pool, net]).all() or min(pool.min(), net.min()) < -1:
                raise ValueError("invalid monthly return")
            for i in range(36, len(dates)):
                x, y = pool[i-36:i], net[i-36:i]
                if np.ptp(x) == 0:
                    raise ValueError(f"constant pool in training window before {dates[i]}")
                dx = x-x.mean()
                beta = (dx @ (y-y.mean())) / (dx @ dx)
                effect = (beta-1)*pool[i]
                rows.append((band, rule, dates[i], beta, effect, net[i]-pool[i]-effect))
    return pd.DataFrame(rows, columns=["band","rule","month","beta","beta_effect","residual"])
