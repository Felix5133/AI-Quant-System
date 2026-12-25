import numpy as np
import pandas as pd
import pytest

from scripts.r19_tail import summarize


def book():
    dates = pd.bdate_range("2025-12-03", periods=21).append(pd.DatetimeIndex(["2026-01-05"]))
    return pd.DataFrame(dict(returns=[-.05, -.03]+[.01]*19+[-.95], equity=100., cash=15.), index=dates)


def test_signed_tail_matched_cost_and_paired_indices():
    x = book()
    books = {"a/base/1":x, "a/f/2":x.assign(returns=x.returns+.015),
             "a/base/2":x.assign(returns=x.returns+.005)}
    result = summarize(books).set_index("strategy")
    assert result.loc["a/base/1", "es05"] == pytest.approx(-.04)
    assert result.loc["a/base/1", "worst"] == -.05
    assert result.loc["a/base/1", "exposure"] == pytest.approx(.85)
    np.testing.assert_allclose(result.loc["a/f/2", ["es_delta","lo","hi"]], .01)
    pd.testing.assert_frame_equal(result, summarize(books).set_index("strategy"))


def test_refuses_mismatched_days_and_missing_returns():
    x = book()
    with pytest.raises(ValueError, match="misaligned"):
        summarize({"a/base/1":x, "a/f/1":x.iloc[1:]})
    with pytest.raises(ValueError, match="invalid"):
        summarize({"a/base/1":x.assign(returns=np.nan)})
