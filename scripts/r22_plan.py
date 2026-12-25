"""Compare industry retention buffers with and without entry gap filtering."""

MODELS = ("base1", "base2", "base3", "gap1", "gap2", "gap3")


def plan(prepared, model, held):
    if model not in MODELS:
        raise ValueError("unknown model")
    multiple = int(model[-1])
    entry = model.startswith("gap")
    result, previous = {}, set()
    for day, (sectors, blocked) in prepared.items():
        excluded = blocked["gap"].difference(held.get(day, ())) if entry else set()
        weights = {}
        for ordered, n, weight in sectors:
            names = [c for c in ordered if c not in excluded]
            if len(names) < n:
                raise ValueError(f"insufficient eligible names {day} {model}")
            keep = [c for c in names[:multiple*n] if c in previous]
            picks = (keep + [c for c in names if c not in keep])[:n]
            weights.update(dict.fromkeys(picks, weight))
        if not weights or max(weights.values()) > .050000001 or abs(sum(weights.values())-1) > 1e-10:
            raise ValueError("invalid weights")
        previous = set(weights)
        result[day] = weights
    return result
