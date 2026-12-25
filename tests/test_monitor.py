import pytest

from quant.monitor import rehearsal


def test_rehearsal_is_synthetic_and_flat_after_reconnect():
    events = rehearsal()
    assert set(events.source) == {"synthetic"}
    assert events.iloc[-1].status == "REJECTED"
    assert events.iloc[-1].equity == pytest.approx(10000-800*.00075)
    assert events.iloc[2].status == "CANCELED"
    assert events.iloc[2].filled == events.iloc[5].filled == 4
