"""R7848. Rebuild prospective probe allocation and check conditional accuracy."""

import ast

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memocalcvalue_verify import _bound, _split
from rtm_repair_memowhichside_verify import _votes


def _choose(inputs, observed, targets):
    # The only accessible reply is the one actually observed at H.
    h, u, v, q = inputs

    def estimate(arg):
        left, right = _split((h, arg, q), [int(observed)], targets)[0]
        return _bound(left, right)[0]

    before = ast.literal_eval(str(h))

    def distance(arg):
        trial = ast.literal_eval(str(arg))
        return sum(abs(i - j) for i, j in zip(before, trial, strict=True))

    a, b = estimate(u), estimate(v)
    pref = int(a > b) - int(a < b)
    far = np.sign(distance(u) - distance(v))
    return pref, 0, -pref, 1, -1, far


def _priority(runs):
    if runs.shape != (64, 4, 3):
        raise ValueError("Expected H, U, V and Q")
    result = np.empty((64, 2, 6), np.int8)
    for i, row in enumerate(runs):
        for h in range(2):
            result[i, h] = _choose(row[:, 0], row[0, 1 + h], row[3, 1:].astype(int))
    return result


def _informative(runs, priority):
    # Response identities are first inspected after the ordering is frozen.
    delta = runs[:, 1:3, 1:].astype(np.int64)
    useful = (delta[..., 0] != delta[..., 1]).astype(np.int64)
    u, v = useful.T
    tickets = (1 + priority) * u[:, None, None] + (1 - priority) * v[:, None, None]
    # Two tools per type, two first observations and two allocation tickets.
    return tickets.reshape(16, 2, 2, 2, 6).sum((2, 3)) / 8


def recount(votes, priority):
    # Count true version zero minus true version one conditional on fixed
    # evidence. Old reliability is in quarters, new reliability in tenths.
    old = np.array([[4, 3], [0, 1]])
    new = np.array([[10, 9], [0, 1]])
    signed = np.zeros((2, 64, 2, 11, 6), dtype=np.int64)
    for h, b in np.ndindex(2, 2):
        delta = old[h] * new[b] - old[1 - h] * new[1 - b]
        u, v = votes[:, :, 0, h, b], votes[:, :, 1, h, b]
        expected = (u + v)[..., None] + (u - v)[..., None] * priority[:, h, None, :]
        signed += delta[:, None, None] * expected[:, :, None]
    # Two tools in a stratum, two truths, forty error tickets, two
    # allocation tickets, two half-points per correct answer.
    return 0.5 + signed.reshape(2, 16, 2, 2, 2, 11, 6).sum(3) / 640


def verify(d, z, x, y):
    runs = np.asarray(d["runs"])
    priority = _priority(runs)
    np.testing.assert_array_equal(d["choice"], priority[..., 0])
    np.testing.assert_array_equal(x["priority"], priority)
    groups = recount(_votes(z["vote"], (2, 64, 2, 2, 2, 11)), priority)
    metrics = {
        "groups": groups,
        "informative": _informative(runs, priority),
        "summary": groups.mean((1, 3)),
        "overall": groups.mean((1, 2)),
    }
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memopickprobe_policy as p

    sources = (7840, 7843, 7846, 7847)
    paths = (
        p.src.file(7840, "data"),
        p.src.file(7843, "policy"),
        p.file(7846, "policy"),
        p.file(7847, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7848,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Predict the reduction in minority support from expression outputs alone. Check committed priorities, then count informative probes and conditional half-points in each family and stratum.",
    }
    if save:
        p.io.save(p.file(7848, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
