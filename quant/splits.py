"""Forward-only folds for fixed-horizon open-to-open labels."""
from numbers import Integral


def walk_forward(size, train, test, horizon, gap=0, expanding=False):
    """Indices refer to signal bars. Each label ends at t + 2 + horizon.

    Exclude labels touching test start and leave gap extra bars before test.
    Test labels must mature within the test block. Tail fragments are dropped.
    """
    params = size, train, test, horizon, gap
    if any(isinstance(x, bool) or not isinstance(x, Integral) for x in params):
        raise ValueError("expected integer bar counts")
    offset = 2 + horizon
    first = train + offset + gap
    if min(train, horizon) < 1 or gap < 0 or test <= offset or first + test > size:
        raise ValueError("invalid window or insufficient data")
    for start in range(first, size-test+1, test):
        stop = start-offset-gap
        yield range(0 if expanding else stop-train, stop), range(start, start+test-offset)


def purged_blocks(size, start, end, horizon, embargo):
    """Two-sided research CV only. Test occupies [start, end), including labels."""
    counts = (size, start, end, horizon, embargo)
    if any(isinstance(i, bool) or not isinstance(i, Integral) for i in counts):
        raise ValueError("integer bar counts required")
    offset = horizon + 2
    if not (0 <= start < end <= size and end-start > offset and horizon > 0 and embargo >= 0):
        raise ValueError("invalid test span")
    train = [*range(start-offset), *range(end+embargo, size-offset)]
    if not train:
        raise ValueError("no usable training rows")
    return train, range(start, end-offset)
