import pytest

from scripts.r11_buy import adjust, _round_lot


@pytest.mark.parametrize("shares,weight", [(0,.004), (1000,.009), (1000,0.), (1000,.015),
                                           (1001,.012)])
def test_entry_sell_exit_boundary_and_odd_lot_unchanged(shares, weight):
    assert adjust("600000", shares, 10., 1e6, weight) == weight


def test_small_buy_keeps_exact_inventory():
    w = adjust("600000", 1000, 10., 1e6, .014)
    assert w < .014 and _round_lot("600000", w*1e6/10.) == 1000
    with pytest.raises(ValueError):
        adjust("600000", 1000, float("nan"), 1e6, .014)
