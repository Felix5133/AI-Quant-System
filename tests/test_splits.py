import pytest

from quant.splits import walk_forward


@pytest.mark.parametrize("expanding", [False, True])
def test_label_maturity(expanding):
    folds = list(walk_forward(744, 168, 96, 24, 4, expanding))
    assert len(folds) == 5
    for i, (train, test) in enumerate(folds):
        assert train[-1] + 2 + 24 + 4 < test[0]
        assert len(train) == 168 + (96*i if expanding else 0)
        assert test[-1] + 2 + 24 == test[0] + 95 < 744


@pytest.mark.parametrize("args", [(20,10,10,1), (60,10,3,1), (100,1,4,1,-1), (100,1,4,0)])
def test_invalid_split(args):
    with pytest.raises(ValueError):
        list(walk_forward(*args))
