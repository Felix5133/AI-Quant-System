import pytest

from scripts.r20_plans import plan as original
from scripts.r22_plan import plan


def sample():
    previous = list(range(39, 59)) + list(range(39)) + [59]
    return {
        1: ([(previous, 20, .05)], {"gap": set(), "base": set()}),
        2: ([(list(range(60)), 20, .05)], {"gap": {39, 40}, "base": set()}),
    }


def test_industry_rank_boundaries():
    data = sample()
    assert set(plan(data, "base1", {})[2]) == set(range(20))
    assert set(plan(data, "base2", {})[2]) == set(range(19)) | {39}
    assert set(plan(data, "base3", {})[2]) == set(range(39, 59))


def test_two_seat_multiples_reproduce_original():
    data = sample()
    held = {2: {39}}
    assert plan(data, "base2", held) == original(data, "base", held)
    assert plan(data, "gap2", held) == original(data, "entry_gap", held)
    picks = plan(data, "gap3", held)[2]
    assert 39 in picks and 40 not in picks
    assert set(plan(data, "gap1", held)[2]) == set(range(20))


def test_invalid_and_infeasible():
    data = sample()
    with pytest.raises(ValueError, match="unknown"):
        plan(data, "gap4", {})
    data[2][1]["gap"] = set(range(41))
    with pytest.raises(ValueError, match="insufficient"):
        plan(data, "gap2", {})
