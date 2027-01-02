"""R7815. Enumerate audit-count pairs and each tool's record outcomes."""

from math import comb

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofieldcheck_verify import _NEXT, _priority
from rtm_repair_memointent_verify import _numeric
from rtm_repair_memowhichside_verify import _votes

_DRIFT = np.array([0.0, 0.25])
_HITS = np.arange(11, 20, 2)


def _mass(n, probs):
    weights = np.array(
        [[comb(n, j) * p**j * (1 - p) ** (n - j) for p in probs] for j in range(n + 1)]
    )
    np.testing.assert_allclose(weights.sum(0), 1.0, rtol=0, atol=1e-14)
    return weights


def _audited(strength, n):
    # Enumerate the counts of changed versions and reliable responses.
    # Cancelling the common add-one denominator avoids spurious rejection
    # at exact ties, including clipped margins and the drift cap of 1/2.
    count = np.arange(n + 1)
    evidence = np.maximum(n - 2 * count, 0)
    choose = 2 * count - n >= strength[..., None, None] * evidence[:, None]
    drift = _mass(n, _DRIFT)
    quality = _mass(n, _HITS / 20)
    return np.einsum("...jk,jd,kq->...dq", choose, drift, quality, optimize=True)


def _accept(margins):
    strength = np.minimum(abs(margins), 1.0)
    result = np.empty((*strength.shape, 2, 5, 8))
    result[..., 0] = _audited(strength, 12)
    result[..., 1] = 1.0
    result[..., 2] = 0.0
    result[..., 3] = 2 * _HITS - 20 >= strength[..., None, None] * np.array(
        [[20], [10]]
    )
    threshold = 4 * (np.arange(13) + 1) >= 3 * 14
    result[..., 4] = _mass(12, _HITS / 20)[threshold].sum(0)
    result[..., 5] = result[..., 0][..., ::-1]
    result[..., 6] = _audited(strength, 4)
    result[..., 7] = _audited(strength, 48)
    return np.clip(result, 0.0, 1.0)


def _branches(vote, output):
    # Conditional on the request, enumerate each actual version and each
    # implementation in use. The two outcomes are correct version and
    # correct output. Their probabilities need not coincide.
    old = np.zeros((*vote.shape, 2, 5, 2))
    fresh = np.zeros_like(old)
    for actual, used in np.ndindex(2, 2):
        odds = np.where(np.arange(2)[:, None] == actual, 1 - _DRIFT, _DRIFT)
        past = np.where(vote == 0, 0.5, vote == (1 - 2 * used))
        received = _HITS / 20 if used == actual else 1 - _HITS / 20
        prediction = output[:, used]
        hit = np.where(prediction == 0, 0.5, prediction == (1 - 2 * actual))
        points = np.column_stack((np.full(64, actual == used), hit))
        weight = np.einsum("qd,ik->iqdk", odds, points)[:, None, :, None, :, None, :]
        old += past[..., None, None, None] * weight
        fresh += received[:, None] * weight
    return old, fresh


def _combine(left, right):
    return np.stack(
        (
            (left[..., 0] + right[..., 0]) / 2,
            left[..., 0] * right[..., 0],
            (left[..., 1] + right[..., 1]) / 2,
            left[..., 1] * right[..., 1],
        ),
        axis=-1,
    )


def reconstruct(x):
    shape = (2, 64, 2, 2, 3)
    margins = _numeric(x["margins"], shape)
    vote = _votes(x["vote"], shape)
    output = _votes(x["output"], (64, 2))
    order = _priority(margins)
    _check({"order": x["order"]}, {"order": order})
    accept = _accept(margins)
    old, fresh = _branches(vote, output)
    result = np.zeros((2, 64, 2, 3, 2, 5, 8, 5))
    for q, r in np.ndindex(2, 2):
        # Only one request can be checked. A rejected report on either
        # side therefore contributes exactly the unchanged pair outcome.
        audit_left = (1 + order[:, :, :, q, r, ..., None, None, None]) / 2
        take_left = audit_left * accept[:, :, :, q]
        take_right = (1 - audit_left) * accept[:, _NEXT][:, :, :, r]
        left, right = old[:, :, :, q], old[:, _NEXT][:, :, :, r]
        unchanged = _combine(left, right)
        change_left = _combine(fresh[:, :, :, q], right)
        change_right = _combine(left, fresh[:, _NEXT][:, :, :, r])
        result[..., :4] += (
            (1 - take_left - take_right)[..., None] * unchanged[..., None, :]
            + take_left[..., None] * change_left[..., None, :]
            + take_right[..., None] * change_right[..., None, :]
        ) / 4
        result[..., 4] += (take_left + take_right) / 4
    groups = (
        result.reshape(2, 16, 4, 2, 3, 2, 5, 8, 5)
        .mean((2, 3))
        .transpose(0, 1, 3, 4, 2, 5, 6)
    )
    overall = groups.mean(1)
    return accept, {
        "groups": groups,
        "overall": overall,
        "summary": overall.mean((1, 2)),
    }


def verify(x, z, y):
    accept, metrics = reconstruct(x)
    _check({"accept": z["accept"]}, {"accept": accept})
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memofieldaudit_policy as p
    import rtm_repair_memofieldcheck_policy as prior

    sources = (7810, 7813, 7814)
    paths = (prior.file(7810, "policy"), p.file(7813, "policy"), p.file(7814, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7815,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Enumerate joint audit counts for each history size, then mix actual and used versions under retention and replacement. Combine independent tool outcomes conditional on the checked side.",
    }
    if save:
        p.io.save(p.file(7815, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
