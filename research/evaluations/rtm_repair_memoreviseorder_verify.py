"""R7866. Exact paired-audit differences and crossed source error rates."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memowhichside_verify import _votes

_RATES = ((5, 2), (2, 5), (9, 1), (1, 9), (4, 4))


def _probability(a, b, n):
    # Count the change in recent errors minus older errors at each
    # independent pair of checks. Work in integer twentieths throughout.
    down = a * (20 - b)
    up = (20 - a) * b
    flat = 400 - down - up
    counts = [1]
    for _ in range(n):
        extended = [0] * (len(counts) + 2)
        for i, v in enumerate(counts):
            extended[i] += v * down
            extended[i + 1] += v * flat
            extended[i + 2] += v * up
        counts = extended
    if sum(counts) != 400**n:
        raise ValueError("Incomplete audit probability mass")
    return (2 * sum(counts[n + 1 :]) + counts[n]) / (2 * 400**n)


def _reverse():
    rows = []
    for a, b in _RATES:
        twelve = _probability(a, b, 12)
        oracle = float(a < b) + 0.5 * (a == b)
        rows.append(
            [
                twelve,
                0.0,
                1.0,
                0.5,
                1 - twelve,
                oracle,
                _probability(a, b, 4),
                _probability(a, b, 48),
            ]
        )
    return np.array(rows)


def _endpoint(votes, early, recent):
    # Under uniform truth the signed difference in observation counts
    # cancels the product of the two error rates. Each source contributes
    # separately according to which implementation reported its answer.
    total = np.zeros((2, 16, 15), dtype=np.int64)
    for h, b in np.ndindex(2, 2):
        signed = (1 - 2 * h) * (10 - early) + (1 - 2 * b) * (10 - recent)
        total += signed * votes[:, :, :, h, b].reshape(2, 16, 8, 15).sum(2)
    # Signed mass is 20*signed out of 400, averaged over two truths,
    # two time orders, four tools and two half-points.
    return 0.5 + total / 640


def _scores(z, reverse):
    votes = _votes(z["vote"], (2, 64, 2, 2, 2, 15))
    groups = np.empty((2, 16, 5, 15, 8))
    for j, (a, b) in enumerate(_RATES):
        normal = _endpoint(votes, a, b)
        # Averaging both original time orders allows a change of variables:
        # instead of swapping observations, exchange the two error laws.
        inverted = _endpoint(votes, b, a)
        groups[:, :, j] = (
            normal[..., None] + (inverted - normal)[..., None] * reverse[j]
        )
    return {"groups": groups, "summary": groups.mean((1, 2))}


def verify(z, x, y):
    reverse = _reverse()
    _check({"reverse": x["reverse"]}, {"reverse": reverse})
    result = _scores(z, reverse)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoreviseorder_policy as p

    sources = (7861, 7864, 7865)
    paths = (p.src.file(7861, "policy"), p.DEST, p.file(7865, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7866,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Count differences in paired audit errors by integer recurrence. Recompute family scores by exchanging the two source error distributions under uniform order and truth.",
    }
    if save:
        p.io.save(p.file(7866, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
