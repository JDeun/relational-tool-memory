"""R7926. Independently verify recheck decisions and scores under changing rates."""

from itertools import product

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memoprecisedrift_verify import _weights
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memowhichside_verify import _votes

_GRID = (0, 2, 4, 6, 9)


def _histories(pairs, m, n):
    return np.array(
        [[u * v for u, v in product(_weights(m, a), _weights(n, b))] for a, b in pairs],
        dtype=object,
    )


def _policy():
    # All four forecasts and both original posteriors are multiples of 1/672.
    # Keep that common unit for the three losses so ties are exact.
    early, recent = np.indices((9, 5))
    decay = 21 * (4 + early + 4 * recent)
    short = 112 * (1 + recent)
    pooled = 48 * (1 + early + recent)
    future = np.stack((decay, short, pooled, (short + pooled) // 2), -1)

    a, b = 17, 70
    first, last = 48 * (1 + np.indices((13, 13)).reshape(2, 169, 1, 1, 1))
    keep = a * first + b * last
    replace_first = a * last + b * future
    replace_last = a * first + b * future
    best = np.minimum(replace_first, replace_last)
    call = best < keep
    # Skip on ties with keeping. Split two tickets when both calls win equally.
    left = call * ((replace_first == best).astype(int) + (replace_first < replace_last))
    tickets = np.stack((2 * (~call), left, 2 * call - left), -1)

    pairs = list(product(_GRID, repeat=2))
    original = _histories(_RATES, 12, 12)
    refresh = _histories(pairs, 8, 4)
    selected = (original @ tickets.reshape(169, -1)).reshape(5, 45, 12)
    counts = (refresh @ selected).reshape(5, 25, 4, 3)
    denom = 2 * 20**36
    if not np.all(counts.sum(-1) == denom):
        raise ValueError("Incomplete audit histories")
    action = np.zeros((5, 25, 4, 3, 2))
    action[..., 0, 0], action[..., 1, 1], action[..., 2, 0] = np.moveaxis(
        np.asarray(counts / denom, dtype=float), -1, 0
    )
    old, current = np.array(pairs).T / 20
    return {
        "cost": np.array([a, b]) / 256,
        "rates": np.array(_RATES) / 20,
        "old": old,
        "current": current,
        "forecast": future / 672,
        "action": action,
    }


def _scores(z, policy):
    votes = _votes(z["vote"], (2, 64, 2, 2, 2, 19))
    # Average over tools and equally likely presentation orders. With balanced
    # truths the constant and interaction terms of a binary vote table cancel.
    # Each remaining contrast multiplies the reliability of its final slot.
    table = votes.reshape(2, 16, 4, 2, 2, 2, 19).mean((2, 3))
    first = (table[:, :, 0] - table[:, :, 1]).mean(2) / 2
    last = (table[:, :, :, 0] - table[:, :, :, 1]).mean(2) / 2
    a, b = policy["rates"].T[:, :, None, None]
    old, current = policy["old"], policy["current"]
    action = policy["action"]
    calls = 1 - action[..., 0, 0]
    # A rechecked answer is always last. Only replacing the earlier record
    # changes which original source occupies the first slot.
    u = a + (b - a) * action[..., 1, 1]
    v = b + (current[:, None] - b) * calls
    groups = 0.5 + np.einsum("mfr,ijp->mfijrp", first, 0.5 - u)
    groups += np.einsum("mfr,ijp->mfijrp", last, 0.5 - v)
    by_pair = groups.mean((1, 2))
    histories = (current == old, current > old, current < old)
    return {
        "groups": groups,
        "summary": groups.mean((1, 2, 3)),
        "byHistory": np.stack([by_pair[:, h].mean(1) for h in histories], 1),
        "calls": calls,
    }


def verify(z, x, y):
    policy = _policy()
    _check({k: x[k] for k in policy}, policy)
    result = _scores(z, policy)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoparalleldecay_policy as p

    io, PINS, src = p.io, p.PINS, p.src
    sources = (7903, 7924, 7925)
    paths = (src.file(7903, "policy"), p.DEST, p.file(7925, "score"))
    result = verify(
        *(io.load(path, PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7926,
        "registration": p.REG,
        "sources": [PINS[n] for n in sources],
        "layout": "Compare integer posterior losses for all audit histories. Recount actions for the full grid of historical and current rates. Score all 19 readers from their two signed vote contrasts.",
    }
    if save:
        io.save(p.file(7926, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
