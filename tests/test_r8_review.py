import numpy as np
import pandas as pd
import pytest

from scripts.r7_prune import ORIGINAL, plans, reduce_once
from scripts.r8_review import fast_targets, sensitivity, validate


def test_ties_and_previous_targets_survive_rank_change():
    x = pd.DataFrame(dict(date=np.repeat([1, 2], 80), code=list(range(80))*2,
                          sector=(["A"]*40 + ["B"]*40)*2))
    x = x.sample(frac=1, random_state=42)
    signal = ((x.date == 2) & (x.code % 40 >= 15)).astype(float)
    old = plans(x, signal.to_frame("score"))["score"]
    new = fast_targets(x, signal)
    assert 0 in new[2] and 5 not in new[2]
    for day in old:
        assert list(old[day].items()) == list(new[day].items())
    with pytest.raises(ValueError, match="invalid panel"):
        fast_targets(x, signal.iloc[::-1])
    with pytest.raises(ValueError, match="invalid panel"):
        fast_targets(x.assign(code=1), signal)


def baseline():
    return pd.DataFrame([dict(band=b, step=0, removed="none", active="orig",
                              annual=0., stress=0., turnover=1., sharpe=1., drawdown=-.1)
                         for b in ORIGINAL])


def test_no_weak_factor_still_requires_finite_baseline():
    stats = baseline().drop(columns=["removed", "active"]).iloc[0].to_dict()
    stats["sharpe"] = np.nan
    _, rows = reduce_once("100-200", dict(quality=.1, low_vol=.1), lambda _: stats)
    with pytest.raises(ValueError, match="invalid performance"):
        validate(pd.concat([pd.DataFrame(rows), baseline().iloc[1:]]))


def test_omit_one_year_compounds_and_excludes_seen_tail():
    rows = baseline()
    rows.loc[2] = rows.loc[0]
    rows.loc[2, ["step", "removed", "active", "annual", "stress"]] = [
        1, "quality", "trial", 1.21**(1/6)-1, 1.21**(1/6)-1]
    dates = pd.date_range("2020-01-31", periods=73, freq="ME")
    book = pd.concat([pd.DataFrame(dict(date=dates, strategy=f"{r.band}/{r.active}/{cost}",
                     returns=[.21 if r.step else 0.] + [0.]*71 + [-1.]))
                     for r in rows.itertuples() for cost in (1, 2)])
    report = sensitivity(rows, book)
    assert len(report) == 12
    assert (report.loc[report.year == 2020, "without"] == 0).all()
    np.testing.assert_allclose(report.loc[report.year > 2020, "without"], 1.21**.2-1)
    with pytest.raises(ValueError, match="invalid daily"):
        sensitivity(rows, book.iloc[1:])
