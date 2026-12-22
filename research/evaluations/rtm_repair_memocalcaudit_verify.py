"""R7836. Independent audit-count integration and conditional arithmetic replay."""

from itertools import product
from math import comb

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofieldshift_verify import _posterior
from rtm_repair_memowhichside_verify import _votes

_QUALITY = tuple(range(11, 20, 2))


def _counts(n, numerator, denominator):
    return tuple(
        comb(n, i) * numerator**i * (denominator - numerator) ** (n - i)
        for i in range(n + 1)
    )


def _accept():
    # R7821 enumerates the 441 pairs of grid points with extra prior mass
    # on the common-rate diagonal, independent of the original fitting code.
    decisions = {}
    for i, j in product(range(9), range(5)):
        mix, shared, split = _posterior(i, j)
        estimates = (mix, (i + j + 1) / 14, (j + 1) / 6, shared, split)
        for k in range(13):
            old = 1 - min(0.5, (k + 1) / 14)
            decisions[i, j, k] = tuple(
                n for n, q in enumerate(estimates) if q + 1e-12 >= old
            )
    result = np.zeros((2, 2, 5, 8))
    denom = 20**12 * 4**12
    for regime, drift, jq in product(range(2), range(2), range(5)):
        q = _QUALITY[jq]
        before = _counts(8, 30 - q if regime else q, 20)
        after = _counts(4, q, 20)
        changes = _counts(12, drift, 4)
        mass = [0] * 5
        for (i, j, k), take in decisions.items():
            weight = before[i] * after[j] * changes[k]
            for n in take:
                mass[n] += weight
        row = result[regime, drift, jq]
        row[:5] = [total / denom for total in mass]
        # With known rates a 75% check wins a tie against 25% drift.
        row[5:] = (int(q >= 20 - 5 * drift), 0, 1)
    return result


def _endpoints(d, z):
    support = np.asarray(d["support"])
    if (
        support.shape != (64, 2, 4, 2, 3, 2)
        or support.dtype.kind not in "iu"
        or (support < 0).any()
    ):
        raise ValueError("Invalid hypothesis support")
    np.testing.assert_array_equal(support[:, :, :, 0], support[:, :, :, 1, :, ::-1])
    shared = support.any((3, 4, 5))
    np.testing.assert_array_equal(shared[::4, :, 2], shared[::4, :, 3])
    votes = _votes(z["vote"], (2, 64, 2, 4, 9))
    np.testing.assert_array_equal(votes[:, ::4, 0, 0], votes[:, ::4, 1, 0])
    totals = np.zeros((2, 16, 2, 5, 9, 5), np.int64)
    history = np.array([[4, 3], [0, 1]])
    probe = np.array([_QUALITY, tuple(20 - q for q in _QUALITY)])
    for h, p in np.ndindex(2, 2):
        # Condition on *observed* versions. Votes against truth 1 have
        # opposite orientation to votes against truth 0. A zero contributes
        # no excess above the 1/2 tie baseline.
        difference = np.outer(history[h], probe[p]) - np.outer(
            history[1 - h], probe[1 - p]
        )
        slot = 2 + int(h != p)
        available = shared[:, p, slot, None]
        old, current, joint = votes[:, :, h, 0], votes[:, :, p, 1], votes[:, :, p, slot]
        signed = np.stack(
            (
                np.where(available, joint, old),
                np.where(available, joint, current),
                joint,
                current,
                old,
            ),
            axis=-1,
        )
        family = signed.reshape(2, 16, 4, 9, 5).sum(2)
        totals += family[:, :, None, None, :, :] * difference[..., None, None]
    # Four tools, two truths, eighty error tickets, signed half-points.
    return 0.5 + totals / (4 * 2 * 80 * 2)


def reconstruct(d, z):
    accept = _accept()
    endpoints = _endpoints(d, z)
    a, b, joint, recent, past = np.moveaxis(endpoints, -1, 0)
    groups = np.empty((2, 2, 16, 2, 5, 9, 11))
    for regime, take in enumerate(accept):
        g = groups[regime]
        g[..., :8] = a[..., None] + (b - a)[..., None] * take[:, :, None, :]
        g[..., 8] = joint
        g[..., 9] = recent
        g[..., 10] = past + (recent - past) * take[:, :, 0, None]
    overall = groups.mean(2)
    return accept, {
        "groups": groups,
        "overall": overall,
        "summary": overall.mean((2, 3)),
    }


def verify(d, z, x, y):
    accept, metrics = reconstruct(d, z)
    _check({"accept": x["accept"]}, {"accept": accept})
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memocalc_data as src
    import rtm_repair_memocalcaudit_policy as p

    sources = (7822, 7825, 7834, 7835)
    paths = (
        src.file(7822, "data"),
        src.file(7825, "policy"),
        p.file(7834, "policy"),
        p.file(7835, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7836,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Integrate the three audit counts with integer frequencies. Condition on observed versions to score fixed endpoints, then mix old and recent choices independently of the current errors.",
    }
    if save:
        p.io.save(p.file(7836, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
