import numpy as np
import pandas as pd
import pytest

from scripts import r12_stress as study
from scripts.r12_pairs import monthly


def test_stress_uses_prefix_cost_and_ignores_next_open(monkeypatch):
    days = pd.to_datetime(["2019-12-31", "2020-01-02", "2020-01-31", "2020-02-03"])
    code = "600000"
    idx = pd.MultiIndex.from_product([days, [code]], names=["date", "code"])
    panel = pd.DataFrame(dict(open=10., close=10., amount=1e9, factor=1.,
                              tradable=True, delisted=False), index=idx)
    original = {days[0]:{code:.01}, days[2]:{code:.014}}
    calls = []
    real = study.replay

    def record(frame, plan, cost):
        calls.append((frame.index[-1][0], cost))
        return real(frame, plan, cost=cost)

    monkeypatch.setattr(study, "replay", record)
    first = study.stressed_targets(panel, original)
    panel.at[(days[3],code), "open"] = 50.
    assert first == study.stressed_targets(panel, original)
    assert first[days[2]][code] < original[days[2]][code]
    assert calls == [(days[2],2)]*2


def test_membership_rejects_same_day_and_mismatched_classification():
    day, stamp = pd.Timestamp("2020-01-31"), pd.Timestamp("2019-12-01")
    sample = pd.DataFrame([dict(date=day, code="A", sector="bank", sector_known=stamp)])
    table = pd.DataFrame([dict(available_date=stamp, code="A", industry="bank"),
                          dict(available_date=day, code="B", industry="bank")])
    mapping, reference = study.membership(sample, table)[day]
    assert "B" not in mapping
    state = {"A":(3,1,10,0), "B":(1,1,10,0)}
    assert study.sector_gap(state, mapping, reference) == pytest.approx((.25,.25))
    with pytest.raises(ValueError, match="late"):
        study.membership(sample.assign(sector_known=day), table)
    with pytest.raises(ValueError, match="mismatch"):
        study.membership(sample.assign(sector="tech"), table)
    with pytest.raises(ValueError, match="invested"):
        study.sector_gap({}, mapping, reference)


def test_invalid_accounting_fails_before_inventory_reconstruction():
    dates = pd.to_datetime(["2021-01-29", "2021-02-01"])
    book = pd.DataFrame(dict(equity=[100.,101.], cash=[100.,0.]), index=dates)
    orders = pd.DataFrame([dict(date=dates[1], signal_date=dates[0], code="A", quantity=1)])
    study.check_path(book, orders)
    with pytest.raises(ValueError):
        study.check_path(book.assign(equity=np.nan), orders)
    with pytest.raises(ValueError):
        study.check_path(book, pd.concat([orders,orders]))
    with pytest.raises(ValueError):
        study.check_path(book, orders.assign(signal_date=dates[1]))


def test_annual_differences_drop_seen_tail_and_compound():
    index = pd.date_range("2020-12-31", periods=7, freq="YE")
    base = pd.DataFrame(dict(returns=0., costs=10.), index=index)
    trial = base.assign(returns=[.1,0,0,0,0,0,-1], costs=9.)
    pairs = study.annual_pairs(base, trial)
    assert len(pairs) == 6
    assert pairs.loc[2020,"omit_bp"] == 0.
    assert pairs.loc[2021,"omit_bp"] == pytest.approx((1.1**.2-1)*1e4)
    assert pairs.fee_delta.eq(-1).all()


def test_paired_log_difference_requires_complete_aligned_months():
    base = pd.Series(.01, index=pd.date_range("2020-01-31", periods=72, freq="ME"))
    trial = base.copy()
    trial.iloc[0] = .02
    assert monthly(base, trial).sum() == pytest.approx(np.log(1.02/1.01))
    with pytest.raises(ValueError):
        monthly(base, trial.iloc[:-1])
    with pytest.raises(ValueError):
        monthly(base.iloc[1:], trial.iloc[1:])
    trial.iloc[-1] = -1
    with pytest.raises(ValueError):
        monthly(base, trial)
