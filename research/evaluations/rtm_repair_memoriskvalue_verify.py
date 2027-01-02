"""R7752. Independently estimate conditional correction values and replay checks."""

import numpy as np
from rtm_repair_apimemo_verify import _check

_RISK = ((25, 25), (20, 30), (15, 35), (10, 40), (5, 45))
_FLIP = np.arange(4) ^ 2


def _panel(record, width, internal):
    votes = np.asarray(record["vote"])
    margin = np.asarray(record["margins"])
    if (
        votes.shape != (2, 4, 1024, width)
        or votes.dtype.kind != "i"
        or votes.min() < -1
        or votes.max() > 1
    ):
        raise ValueError("Invalid reader votes")
    if (
        margin.shape != votes.shape
        or margin.dtype.kind != "f"
        or not np.isfinite(margin).all()
    ):
        raise ValueError("Invalid reader margins")

    def select(a):
        return np.take(a, (internal, 11, 12), axis=-1).transpose(1, 2, 0, 3)

    # Both option shifts and the final answer reversal change display parity.
    direction = np.tile([1, -1, -1, 1, -1, 1, 1, -1], 128)
    truth = np.outer([1, -1, -1, 1], direction)
    signed = truth[..., None, None] * select(votes)
    return np.abs(select(margin)).astype(np.float64, copy=False), signed


def fit(first, second):
    margins, signed = zip(_panel(first, 20, 15), _panel(second, 24, 0), strict=True)
    x = np.concatenate(margins).reshape(-1, 2, 3)
    # In units of half a point, a correction replaces a vote against
    # the inverted target by the vote in the newly observed world.
    delta = np.concatenate([s + s[_FLIP] for s in signed]).reshape(-1, 2, 3)
    edges = np.arange(1, 4) * (len(x) // 4)
    order = np.sort(x, axis=0)
    bounds = ((order[edges - 1] + order[edges]) / 2).transpose(1, 2, 0)
    values = np.empty((2, 3, 4))
    for model, reader in np.ndindex(2, 3):
        loc = np.searchsorted(bounds[model, reader], x[:, model, reader], side="right")
        total = np.bincount(loc, weights=delta[:, model, reader], minlength=4)
        count = np.bincount(loc, minlength=4)
        values[model, reader] = (total + 128 * total.sum() / len(x)) / (
            2 * (count + 128)
        )
    return bounds, values


def _indices():
    # Mixed radix decomposition of the saved pair index. The two readers
    # share a display layout and can have independent observed worlds.
    g, pair, u, v, k = np.unravel_index(np.arange(24576), (16, 6, 4, 4, 16))
    left, right = np.triu_indices(4, k=1)
    return (u, 64 * g + 16 * left[pair] + k), (v, 64 * g + 16 * right[pair] + k)


def _compare(a, b):
    return (a > b).astype(np.int8) - (a < b).astype(np.int8)


def _orders(confidence, bounds, values):
    bins = (confidence[..., None] >= bounds).sum(-1)
    estimated = values[np.arange(2)[:, None], np.arange(3), bins]
    i, j = _indices()
    a, b = estimated[i], estimated[j]
    orders = np.zeros((5, 2, 24576, 2, 3, 5), np.int8)
    orders[..., 1] = _compare(confidence[i], confidence[j])
    orders[..., 3] = _compare(a, b)
    for t, (lo, hi) in enumerate(_RISK):
        for direction, (x, y) in enumerate(((lo, hi), (hi, lo))):
            orders[t, direction, ..., 2] = int(x > y) - int(x < y)
            orders[t, direction, ..., 4] = _compare(x * a, y * b)
    return orders


def _totals(signed, orders):
    i, j = _indices()
    a, b = signed[i], signed[j]
    gain = signed + signed[_FLIP]
    da, db = gain[i], gain[j]
    counts = np.zeros((2, 5, 2, 16, 3, 5), np.int64)
    for t, (lo, hi) in enumerate(_RISK):
        for direction, (x, y) in enumerate(((lo, hi), (hi, lo))):
            # In units of 1/200 for each request, the unchecked score is
            # 100 + (100 - 2*risk)*signed. Multiply by two to split ties.
            base = 2 * (200 + (100 - 2 * x) * a + (100 - 2 * y) * b) + x * da + y * db
            slope = x * da - y * db
            for wrong in range(2):
                decision = orders[t, direction ^ wrong]
                credit = base[..., None] + slope[..., None] * decision
                counts[wrong, t] += (
                    credit.reshape(16, -1, 2, 3, 5).sum(axis=1).swapaxes(0, 1)
                )
    # Two requests per pair, two risk directions and 1536 pairs per family.
    denom = 800 * 2 * 1536
    return {"groups": counts / denom, "overall": counts.sum(3) / (denom * 16)}


def reconstruct(first, second, test):
    bounds, values = fit(first, second)
    confidence, signed = _panel(test, 36, 0)
    orders = _orders(confidence, bounds, values)
    return {"bounds": bounds, "values": values, "orders": orders}, _totals(
        signed, orders
    )


def verify(first, second, test, z, y):
    decisions, metrics = reconstruct(first, second, test)
    _check({k: z[k] for k in decisions}, decisions)
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memoriskvalue_policy as p

    sources = (7707, 7722, 7740, 7750, 7751)
    z = p.io.load(p.file(7750, "policy"), p.PINS[7750])
    y = p.io.load(p.file(7751, "score"), p.PINS[7751])
    result = verify(*p.inputs(), z, y)
    metadata = {
        "run": 7752,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Fit four shrunk correction values from sorted training margins. Reconstruct priority under both risk directions, then sum integer paired credit with correct or reversed risk reports.",
    }
    if save:
        p.io.save(p.file(7752, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
