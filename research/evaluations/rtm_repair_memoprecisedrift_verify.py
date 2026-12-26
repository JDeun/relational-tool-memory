"""R7899. Exact posterior forecasts and independent audit replay with drift."""

from fractions import Fraction
from itertools import product
from math import comb

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memopreciseaudit_verify import _REFRESH, _scores
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES


def _sequence(n, k):
    # Uniform rates give equal prior mass to every possible count, then
    # equal mass to all sequences yielding that count.
    return Fraction(1, (n + 1) * comb(n, k))


def _forecast(i, j):
    # Predict by appending one error to the observed sequence and taking
    # the ratio of integrated sequence probabilities.
    shared = _sequence(12, i + j)
    split = _sequence(8, i) * _sequence(4, j)
    shared_next = _sequence(13, i + j + 1)
    split_next = _sequence(8, i) * _sequence(5, j + 1)
    pool = shared_next / shared
    recent = split_next / split
    mixture = (shared_next + split_next) / (shared + split)
    return mixture, pool, recent, (pool + recent) / 2


def _routes(a, b, forecasts):
    # Scale the forecasts to the same units as the older audit counts,
    # retaining rational arithmetic to resolve ties without a tolerance.
    counts = (a, b)
    out = np.zeros((6, 3, 2), np.int8)
    out[5, 0, 0] = 4
    for slot in (1, 2):
        current = counts[slot - 1]
        other = counts[2 - slot]
        if current < other:
            continue
        mass = 1 if current == other else 2
        for arm, c in enumerate(forecasts):
            accept = c < current
            target = slot if accept else 0
            retained = c if accept else current
            left, right = (retained, other) if slot == 1 else (other, retained)
            # This includes sorting rejected records for the first four arms.
            out[arm, target, 0] += mass * ((left >= right) + (left > right))
            out[arm, target, 1] += mass * ((left <= right) + (left < right))
            if arm == 1:
                out[4, target, int(target == 1)] += 2 * mass
    return out


def _weights(n, p):
    return [comb(n, k) * p**k * (20 - p) ** (n - k) for k in range(n + 1)]


def _policy():
    forecasts = [_forecast(i, j) for i, j in product(range(9), range(5))]
    scaled = [tuple(14 * x - 1 for x in line) for line in forecasts]
    decisions = np.stack(
        [
            _routes(a, b, line)
            for a, b in product(range(13), repeat=2)
            for line in scaled
        ]
    )
    original = np.array(
        [[u * v for u, v in product(_audit(a, 20), _audit(b, 20))] for a, b in _RATES],
        dtype=object,
    )
    recheck = np.array(
        [
            [
                u * v
                for u, v in product(_weights(8, 9 - r if drift else r), _weights(4, r))
            ]
            for drift in range(2)
            for r in _REFRESH
        ],
        dtype=object,
    )
    # Integrate the original sources first so the same routing table
    # applies under either history of the refreshed source.
    selected = (original @ decisions.reshape(169, -1)).reshape(5, 45, 36)
    counts = (recheck @ selected).reshape(5, 2, 4, 6, 3, 2).swapaxes(0, 1)
    denom = 4 * 20**36
    if not np.all(counts.sum((-1, -2)) == denom):
        raise ValueError("Incomplete audit histories")
    return {
        "rates": np.array(_RATES) / 20,
        "error": np.array(_REFRESH) / 20,
        "forecast": np.asarray(forecasts, dtype=float).reshape(9, 5, 4),
        "action": np.asarray(counts / denom, dtype=float),
    }


def verify(z, x, y):
    policy = _policy()
    _check({k: x[k] for k in policy}, policy)
    panels = [
        _scores(z, {**policy, "action": arm})["groups"] for arm in policy["action"]
    ]
    groups = np.stack(panels, axis=2)
    result = {"groups": groups, "summary": groups.mean((1, 2, 3, 4))}
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoprecisedrift_policy as p

    sources = (7885, 7897, 7898)
    paths = (p.src.file(7885, "policy"), p.DEST, p.file(7898, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7899,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Predict one further error using exact ratios of sequence probabilities. Recount decisions under steady and reversed recheck histories and score every reader from its two endpoints.",
    }
    if save:
        p.io.save(p.file(7899, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
