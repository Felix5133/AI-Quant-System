import numpy as np
import pandas as pd

from quant.validation import candidates, verify


def test_unseen_month_cannot_change_selection_or_prior_fills():
    idx = pd.date_range("2025-01-01", periods=840, freq="1h", tz="UTC")
    price = 100 + np.sin(np.arange(len(idx)) / 6)
    bars = pd.DataFrame(dict(open=price, close=price, volume=100.,
                             funding=np.where(idx.hour % 8 == 0, .0001, np.nan)), index=idx)
    train, test = bars[:744], bars[744:].copy()
    targets, selected = candidates(train, test)
    assert selected["rolling"]["train_end"] == str(idx[719])
    original = list(verify(test, targets[["rolling"]]))
    test.iloc[60:, :2] *= 1.1
    changed, chosen = candidates(train, test)
    assert selected == chosen
    pd.testing.assert_frame_equal(targets[:60], changed[:60])
    assert len(original) == 4
    for before, after in zip(original, verify(test, changed[["rolling"]])):
        pd.testing.assert_frame_equal(before[2][:60], after[2][:60])
