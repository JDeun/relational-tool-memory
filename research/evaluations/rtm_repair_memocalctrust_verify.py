"""R7830. Check which records are retained and integrate joint report errors."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memowhichside_verify import _votes

# For each observed version bit, count its mass given the true version.
# History uses four equiprobable tickets and the check uses five.
_HISTORY = np.array([[4, 3, 2], [0, 1, 2]])
_PROBE = np.array([[3, 4, 5], [2, 1, 0]])


def _choice(common, past, recent):
    trust = int(recent >= past)
    reverse = int(recent <= past)
    if common:
        return 2, 2, 0, 1, trust, 2, 2
    return trust, 2, 0, 1, trust, 1, reverse


def _route(support):
    a = np.asarray(support)
    if a.shape != (64, 2, 4, 2, 3, 2) or a.dtype.kind not in "iu" or (a < 0).any():
        raise ValueError("Expected nonnegative expression counts")
    np.testing.assert_array_equal(a[:, :, :, 0], a[:, :, :, 1, :, ::-1])
    table = np.empty((2, 3, 3, 7), dtype=np.int8)
    for common, i, j in np.ndindex(2, 3, 3):
        # Compare the two accuracies on the same scale of twentieths.
        table[common, i, j] = _choice(common, 5 * _HISTORY[0, i], 4 * _PROBE[0, j])
    routes = np.empty((64, 2, 2, 3, 3, 7), dtype=np.int8)
    for h, p in np.ndindex(2, 2):
        # F is indexed by the observed check's version, not the actual version.
        joint = 2 if h == p else 3
        valid = a[:, p, joint].any(axis=(1, 2, 3))
        routes[:, h, p] = table[valid.astype(int)]
    # Identical first replies cannot reveal which version gave them.
    np.testing.assert_array_equal(routes[::4, 0], routes[::4, 1])
    return routes


def _integrate(votes, route):
    totals = np.zeros((2, 64, 3, 3, 9, 7), dtype=np.int64)
    for h, p in np.ndindex(2, 2):
        candidates = np.stack(
            (votes[:, :, h, 0], votes[:, :, p, 1], votes[:, :, p, 2 + (h != p)]),
            axis=-1,
        )
        take = route[:, h, p]
        selected = np.take_along_axis(
            candidates[:, :, None, None], take[None, ..., None, :], axis=-1
        )
        # Marginalize over both truths at fixed observed evidence. Signed
        # votes contribute two, one or zero half-points when truth is 0.
        first = np.outer(_HISTORY[h], _PROBE[p])[..., None, None]
        second = np.outer(_HISTORY[1 - h], _PROBE[1 - p])[..., None, None]
        totals += first * (1 + selected) + second * (1 - selected)
    # Each tool has two possible truths, twenty tickets and half-point rewards.
    grouped = totals.reshape(2, 16, 4, 3, 3, 9, 7).sum(2)
    return {
        "groups": grouped / (4 * 80),
        "overall": totals.sum(1) / (64 * 80),
        "summary": totals.sum((1, 2, 3)) / (64 * 9 * 80),
    }


def verify(d, z, x, y):
    route = _route(d["support"])
    np.testing.assert_array_equal(x["route"], route)
    votes = _votes(z["vote"], (2, 64, 2, 4, 9))
    np.testing.assert_array_equal(votes[:, ::4, 0, 0], votes[:, ::4, 1, 0])
    metrics = _integrate(votes, route)
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memocalc_data as src
    import rtm_repair_memocalctrust_policy as p

    sources = (7822, 7825, 7828, 7829)
    paths = (
        src.file(7822, "data"),
        src.file(7825, "policy"),
        p.file(7828, "policy"),
        p.file(7829, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7830,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Recompute seven routes from joint support and reliability. Condition on each observed pair and combine the two true versions in exact integer half-points.",
    }
    if save:
        p.io.save(p.file(7830, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
