"""R7914. Exact skip decisions for stable and reversed recheck histories."""

from fractions import Fraction
from itertools import product

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values
from rtm_repair_memomasknumorder_verify import _scores
from rtm_repair_memopreciseaudit_verify import _REFRESH
from rtm_repair_memoprecisedrift_verify import _forecast, _weights
from rtm_repair_memoreviseorder_verify import _RATES


def _check_threshold(a, b):
    # Check the registered simplification against direct loss minimization
    # at every pooled audit history whenever its cost premise applies.
    if 0 < a <= b:
        for i, j, k in product(range(13), repeat=3):
            best = min(a * j + b * k, a * i + b * k)
            call = best < a * i + b * j
            if call != (b * k < b * j + a * max(i - j, 0)):
                raise ValueError("Incorrect intervention threshold")


def _routes(a, b, i, j, forecasts):
    # Gains relative to retaining the original pair are b*(j-k) for a
    # later recheck and b*(j-k)+a*(i-j) for the earlier one. The common
    # additive offset in the posterior counts cancels.
    out = np.zeros((6, 3, 2), np.int8)
    difference = a * (i - j)
    for method, k in enumerate(forecasts):
        if b * (j - k) + max(0, difference) <= 0:
            out[method, 0, 0] = 2
        else:
            out[method, 1, 1] = (difference >= 0) + (difference > 0)
            out[method, 2, 0] = (difference <= 0) + (difference < 0)
    out[4, 0, 0] = 2
    out[5, 1, 1] = (i >= j) + (i > j)
    out[5, 2, 0] = (i <= j) + (i < j)
    return out


def _policy(prior):
    cost = _values(prior["cost"], (2,))
    # Convert the two measured losses to integer units without rounding.
    left, right = map(Fraction, cost.tolist())
    a, b = left.numerator * right.denominator, right.numerator * left.denominator
    _check_threshold(a, b)
    forecast = [_forecast(i, j) for i, j in product(range(9), range(5))]
    scaled = [tuple(14 * f - 1 for f in row) for row in forecast]
    routes = np.stack(
        [
            _routes(a, b, i, j, row)
            for i, j in product(range(13), repeat=2)
            for row in scaled
        ]
    )
    original = np.array(
        [
            [u * v for u, v in product(_weights(12, e), _weights(12, f))]
            for e, f in _RATES
        ],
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
    chosen = (original @ routes.reshape(169, -1)).reshape(5, 45, 36)
    counts = (recheck @ chosen).reshape(5, 2, 4, 6, 3, 2).swapaxes(0, 1)
    denom = 2 * 20**36
    if not np.all(counts.sum((-1, -2)) == denom):
        raise ValueError("Missing audit probability mass")
    return {
        "rates": np.array(_RATES) / 20,
        "error": np.array(_REFRESH) / 20,
        "action": np.asarray(counts / denom, dtype=float),
    }


def verify(z, prior, x, y):
    policy = _policy(prior)
    _check({k: x[k] for k in policy}, policy)
    groups = np.stack(
        [_scores(z, {**policy, "action": a})["groups"] for a in policy["action"]],
        axis=2,
    )
    result = {"groups": groups, "summary": groups.mean((1, 2, 3, 4))}
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memomasknumshift_policy as p
    import rtm_repair_memomasknumskip_policy as prior

    sources = (7903, 7909, 7912, 7913)
    paths = (p.src.file(7903, "policy"), prior.DEST, p.DEST, p.file(7913, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7914,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Keep the prior action costs fixed. Check the pooled threshold at all audit counts and compare exact rational gains under four forecasts. Recount the action probabilities and all 19 readers under each history.",
    }
    if save:
        p.io.save(p.file(7914, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
