"""Measure scoring on a fixed panel, excluding copies, checks, and execution."""
from statistics import median
from time import perf_counter_ns

import numpy as np
import pandas as pd


def benchmark(sample, original, reduced, repeats=9):
    """Return milliseconds and relative change. Negative change means less time."""
    if not isinstance(sample, pd.DataFrame) or sample.empty:
        raise ValueError("expected a nonempty panel")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("expected a positive repeat count")
    pairs = (("original", original), ("reduced", reduced))
    times = {name: [] for name, _ in pairs}
    for trial in range(repeats + 1):
        # Warm both scorers once, then alternate which scorer goes first.
        for name, score in pairs[::1 if trial % 2 else -1]:
            panel = sample.copy(deep=True)
            start = perf_counter_ns()
            result = score(panel)
            elapsed = (perf_counter_ns() - start) / 1e6
            if not isinstance(result, pd.Series) or not result.index.equals(sample.index):
                raise ValueError(f"{name}: misaligned scores")
            if not np.isfinite(result.to_numpy(dtype=float, na_value=np.nan)).all():
                raise ValueError(f"{name}: nonfinite scores")
            if trial:
                times[name].append(elapsed)
            del result
    before = median(times["original"])
    after = median(times["reduced"])
    if before <= 0:
        raise ValueError("original score time below timer resolution")
    return dict(rows=len(sample), repeats=repeats,
                original_ms=times["original"], reduced_ms=times["reduced"],
                original_median_ms=before, reduced_median_ms=after,
                change_ms=after-before, change_pct=100*(after-before)/before)
