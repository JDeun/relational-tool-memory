"""R7944. Bound profile selection by exact audit and outcome counts."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memopersistcal_verify import _AUDIT, _histories
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memowhichside_verify import _votes

_TOOL = 2 * 2 * 2 * 20**2


def _points(z):
    v = _votes(z["vote"], (2, 3, 64, 2, 2, 2, 9))
    # Two orders and two truths per tool, two half-points per correct
    # choice and 400 equiprobable tickets for the two current errors.
    counts = np.zeros((2, 64, 5, 9, 3), dtype=np.int64)
    for r, (a, b) in enumerate(_RATES):
        for t, h, k in np.ndindex(2, 2, 2):
            weight = (a if h != t else 20 - a) * (b if k != t else 20 - b)
            credit = 1 + (1 - 2 * t) * v[:, :, :, :, h, k]
            counts[:, :, r] += weight * credit.sum(3).transpose(0, 2, 3, 1)
    return counts


def _upper(points):
    # Sum over hidden tools before optimizing. Multiplying the unnormalized
    # posterior by the prior probability of each history cancels its
    # denominator, so no division is needed before the maximization.
    pooled = points.sum(1)
    readers = points.shape[-2]
    joint = (_histories().T @ pooled.reshape(2, 5, -1)).reshape(2, 169, readers, 3)
    audit = joint.max(-1).sum(1)
    known = pooled.max(-1).sum(1)
    specific = points.max(-1).sum((1, 2))
    if np.any(audit > known.astype(object) * _AUDIT) or np.any(known > specific):
        raise ValueError("Inconsistent oracle bounds")
    denom = 5 * 64 * _TOOL
    return np.stack(
        (
            np.asarray(audit / (_AUDIT * denom), dtype=float),
            known / denom,
            specific / denom,
        ),
        axis=1,
    )


def verify(z, x, y):
    points = _points(z)
    base = {"accuracy": points / _TOOL, "rates": np.array(_RATES) / 20}
    _check({k: x[k] for k in base}, base)
    # A shared selector must compare both readers at the same profile.
    # Negative upper bounds are possible. Abstention is not available.
    diff = points[..., :1, :] - points[..., [8, 1, 6], :]
    result = {"upper": _upper(points), "shared": _upper(diff)}
    _check({k: y[k] for k in result}, result)
    return {"accuracy": base["accuracy"], **result}


def report(*, save=False):
    import rtm_repair_memopersistlimit_policy as p

    sources = (7933, 7942, 7943)
    paths = (p.src.file(7933, "policy"), p.file(7942, "policy"), p.file(7943, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7944,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Recount every tool under independent errors. Optimize exact counts conditional on audit history, source rates and tool. Compare readers at the same profile before maximizing differences.",
    }
    if save:
        p.io.save(p.file(7944, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
