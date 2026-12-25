import pytest
from quant.splits import purged_blocks


def test_embargo_and_label_end():
    train, test = purged_blocks(40, 10, 20, 3, 4)
    assert list(test) == list(range(10, 15))
    assert train == [*range(5), *range(24, 35)]
    assert all(t+5 < 10 or t >= 24 for t in train)


@pytest.mark.parametrize("start,end", [(-1,10),(0,41),(5,10),(0,40)])
def test_no_empty_or_invalid_blocks(start,end):
    with pytest.raises(ValueError):
        purged_blocks(40, start, end, 3, 4)
