"""Synthetic identities only, not evidence of strategy performance."""
import json

import numpy as np
import pytest

from quant.statistics import _by, evaluate, hac_se


def test_hac_bartlett_weights():
    x = np.array([-1., -1., 1., 1.])
    assert hac_se(x, 0) == .5
    assert hac_se(x, 1) == pytest.approx(np.sqrt(5) / 4)
    with pytest.raises(ValueError):
        hac_se(x, 4)


def test_dependence_adjustment_keeps_failed_trial():
    a, b, c = _by([.03, .02, None])
    assert a == b == pytest.approx(.03 * 5.5 / 2)
    assert c is None


def test_cscv_regime_reversal_and_stable_winner():
    noise = np.tile([-.01, .01], 12)
    a = np.repeat([.002, -.002], 12) + noise
    reversal = evaluate(np.column_stack([a, -a]))
    assert reversal["cscv_splits"] == 20
    assert reversal["pbo"] == 1
    stable = evaluate(np.column_stack([noise+.002, noise-.002]))
    assert stable["pbo"] == 0
    assert stable["dsr_threshold"] > 0
    assert stable["trials"] == 2
    for row in stable["columns"]:
        assert row["dsr"] < row["psr"]


def test_degenerate_and_unavailable_diagnostics():
    x = np.tile([-.01, .01], 12)
    result = evaluate(np.column_stack([x, np.full(24, .1)]))
    assert result["columns"][0]["psr"] == .5
    assert result["columns"][0]["dsr"] is None
    assert all(v is None for v in result["columns"][1].values())
    assert result["pbo"] is None
    assert evaluate(x[:, None])["dsr_threshold"] is None
    json.dumps(result, allow_nan=False)


def test_bootstrap_reproducible_and_shared_across_columns():
    x = np.random.default_rng(0).normal(0, .01, size=61)
    matrix = np.column_stack([x, -x])
    a = evaluate(matrix)
    assert a == evaluate(matrix)
    lo, hi = a["columns"][0]["bootstrap_mean_ci95"]
    assert lo < x.mean() < hi
    assert a["columns"][1]["bootstrap_mean_ci95"] == pytest.approx([-hi, -lo])
    json.dumps(a, allow_nan=False)


@pytest.mark.parametrize("bad", [np.zeros((3, 4)), np.ones(10), np.empty((7, 0)),
                                 np.full((31, 2), np.nan), np.full((24, 1), np.inf)])
def test_reject_bad_inputs(bad):
    with pytest.raises(ValueError):
        evaluate(bad)
