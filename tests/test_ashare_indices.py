import pytest

from scripts.ashare_indices import _normalize


def test_documented_anomaly_is_logged_not_repaired():
    row = ["2015-03-27", 95., 97., 99., 99., 100.]
    df, issues = _normalize([row])
    assert issues == ["2015-03-27"]
    assert df.close.iloc[0] == 97.
    assert "high" not in df and "low" not in df
    with pytest.raises(ValueError):
        _normalize([["2015-03-26", *row[1:]]])


def test_malformed_sessions():
    row = ["2025-01-02", 95., 97., 99., 94., 100.]
    for sample in ([row, row], [["2025-01-04", *row[1:]]], [[*row[:2], float("nan"), *row[3:]]]):
        with pytest.raises(ValueError):
            _normalize(sample)
