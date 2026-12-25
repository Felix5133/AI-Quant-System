import numpy as np
import pandas as pd
from quant.models import predictions


def test_future_changes_cannot_change_training_or_prior_orders():
    idx = pd.date_range("2025-01-01", periods=840, freq="1h", tz="UTC")
    price = 100 + np.random.default_rng(21).normal(size=len(idx))
    bars = pd.DataFrame(dict(open=price, close=price,
                             funding=np.where(idx.hour % 8 == 0, .0001, np.nan)), index=idx)
    train, test = bars[:744], bars[744:].copy()
    original, info = predictions(train, test)
    assert info["last_label"] == str(idx[719])
    test.iloc[60:, :2] *= 1.1
    changed, updated = predictions(train, test)
    assert info == updated
    pd.testing.assert_frame_equal(original[:60], changed[:60])
    assert set(original) == {"linear","logistic","xgb","lgb","vote"}
    assert original.isin([-1,0,1]).all().all()
