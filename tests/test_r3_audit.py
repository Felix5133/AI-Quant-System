"""Small constructed ledgers only. The real archives are verified via scripts.r3_audit."""
import numpy as np
import pandas as pd
import pytest

from scripts.r3_audit import classifications, reserves, charges, benchmark, inputs


def test_reject_one_directory_as_two_runs(tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        inputs(tmp_path, tmp_path/".")


def test_latest_complete_snapshot_excludes_signal_day():
    days = pd.date_range("2024-01-01", periods=3)
    labels = pd.DataFrame(dict(code="600000", available_date=days, snapshot_date=days,
                               industry=["A", "B", "C"]))
    sample = pd.DataFrame(dict(code=["600000"], date=days[2], sector_known=days[1], sector="B"))
    classifications(sample, "sector", labels)
    for date, name in [(days[0], "A"), (days[2], "C")]:
        with pytest.raises(ValueError, match="vintage"):
            classifications(sample.assign(sector_known=date, sector=name), "sector", labels)


def test_double_cost_stresses_minimum_commission_and_impact_only():
    dates = pd.to_datetime(["2022-04-28", "2023-08-28"])
    actual = charges(np.array([1000., 20_000.]), dates, True, 2)
    np.testing.assert_allclose(actual, [[10., .02, 1., 1.], [12., .2, 10., 20.]])


def test_reserve_uses_prior_cash_and_worst_open_including_minimum_commission():
    days = pd.date_range("2024-01-01", periods=2)
    index = pd.MultiIndex.from_product([days, ["600000"]], names=["date", "code"])
    market = pd.DataFrame(dict(pre_close=10.), index=index)
    fills = pd.DataFrame(dict(strategy=["100-200/double"], date=days[1], side="buy",
                              code="600000", price=10., quantity=100))
    required = 1100. + 10. + 1.1 + .011
    ledger = pd.DataFrame(dict(strategy="100-200/double", date=days, cash=[required, 5000.]))
    reserves(market, ledger, fills)
    with pytest.raises(ValueError, match="reserve"):
        reserves(market, ledger.assign(cash=[required-.001, 5000.]), fills)


def test_benchmark_marks_halts_at_prior_close_and_delistings_at_zero():
    days = pd.to_datetime(["2024-01-31", "2024-02-29"])
    names = ["000001", "600000"]
    idx = pd.MultiIndex.from_product([days, names], names=["date", "code"])
    panel = pd.DataFrame(dict(close=[10., 10., np.nan, np.nan], factor=1.,
                              tradable=[True, True, False, False],
                              delisted=[False, False, False, True]), index=idx)
    sample = pd.DataFrame(dict(date=days[0], code=names, band=["100-200", "200-500"]))
    monthly = pd.DataFrame({"100-200/pool":[0.], "200-500/pool":[-1.]})
    benchmark(panel, sample, days, monthly)
    with pytest.raises(AssertionError):
        benchmark(panel, sample, days, monthly*0)
