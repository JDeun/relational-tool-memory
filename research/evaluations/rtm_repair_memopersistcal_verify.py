"""R7941. Recover posterior choices exactly before inspecting confirmation votes."""

from itertools import product

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memowhichside_verify import _votes

_FAMILY = 32 * 20
_AUDIT = 20**24


def _points(data):
    v = _votes(data["vote"], (2, 3, 64, 2, 2, 2, 9))

    def endpoint(first_wrong):
        # Two truths, two time orders and four tools. Credit is in
        # half-points, so every family has a denominator of 32.
        delta = v[:, :, :, :, first_wrong, 0] - v[:, :, :, :, 1 - first_wrong, 1]
        return 16 + delta.reshape(2, 3, 16, 8, 9).sum(3).transpose(0, 2, 3, 1)

    # Flipping both observations complements the credit after averaging
    # over the two truths. This leaves just two independent endpoints.
    clean = endpoint(0)
    wrong = endpoint(1)
    return np.stack(
        [(20 - a - b) * clean + (a - b) * wrong + 32 * b for a, b in _RATES], axis=2
    )


def _histories():
    counts = np.array(
        [[u * v for u, v in product(_audit(a, 20), _audit(b, 20))] for a, b in _RATES],
        dtype=object,
    )
    if not np.all(counts.sum(1) == _AUDIT):
        raise ValueError("Incomplete audit distribution")
    return counts


def _winner(values, denominator):
    # Two decision tickets allow a fair split when the extremes tie.
    # Use the conditional probability denominator in the tolerance check.
    high = max(values)
    winners = [(high - value) * 10**12 <= denominator for value in values]
    if winners[1]:
        return 0, 2, 0
    if winners[0] and winners[2]:
        return 1, 0, 1
    return (2, 0, 0) if winners[0] else (0, 0, 2)


def _policy(dev):
    total = _points(dev).sum(1)
    histories = _histories()
    # The common uniform prior cancels. The denominator still depends on
    # the observed counts, especially for histories with very little mass.
    joint = (histories.T @ total.reshape(2, 5, 27)).reshape(2, 169, 9, 3)
    norm = histories.sum(0) * (_FAMILY * 16)
    ticks = np.empty((2, 169, 9, 3), dtype=np.int64)
    for model, h, reader in np.ndindex(2, 169, 9):
        ticks[model, h, reader] = _winner(joint[model, h, reader], norm[h])
    mixed = histories @ ticks.reshape(2, 169, 27)
    return {
        "accuracy": total / (_FAMILY * 16),
        "choice": ticks.reshape(2, 13, 13, 9, 3) / 2,
        "mix": np.asarray(mixed / (2 * _AUDIT), dtype=float).reshape(2, 5, 9, 3),
        "rates": np.array(_RATES) / 20,
    }


def _scores(z, policy):
    profile = _points(z) / _FAMILY
    calibrated = (profile * policy["mix"][:, None]).sum(-1)
    # The original two-error rule uses a common profile for every reader.
    i, j = np.indices((13, 13)).reshape(2, -1)
    fixed = np.stack((i >= j + 2, abs(i - j) < 2, j >= i + 2), axis=-1)
    baseline = np.asarray((_histories() @ fixed.astype(int)) / _AUDIT, dtype=float)
    original = (profile[:, :, :, 0] * baseline).sum(-1)
    neutral = profile[:, :, :, 0, 1]
    groups = np.concatenate(
        (calibrated, original[..., None], neutral[..., None]), axis=-1
    )
    return {
        "groups": groups,
        "summary": groups.mean((1, 2)),
        "guard": (calibrated[..., 0] - original).mean(1),
    }


def verify(dev, z, x, y):
    policy = _policy(dev)
    _check({k: x[k] for k in policy}, policy)
    result = _scores(z, policy)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoparallel_data as dev
    import rtm_repair_memopersist_data as src
    import rtm_repair_memopersistcal_policy as p

    sources = (7921, 7933, 7939, 7940)
    paths = (
        dev.file(7921, "policy"),
        src.file(7933, "policy"),
        p.file(7939, "policy"),
        p.file(7940, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7941,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Recreate per-profile development accuracy and compare exact posterior gains for each audit history. Apply the fixed distributions to confirmation votes and independently check the two-error and neutral baselines.",
    }
    if save:
        p.io.save(p.file(7941, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
