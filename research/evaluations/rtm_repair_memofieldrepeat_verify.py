"""R7818. Audit multiplicities via independent weighted-count distributions."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofieldaudit_verify import _HITS, _branches, _combine
from rtm_repair_memofieldcheck_verify import _NEXT, _priority
from rtm_repair_memointent_verify import _numeric
from rtm_repair_memowhichside_verify import _votes


def _distribution(weights, numerator, denominator):
    # One Bernoulli draw per distinct event. Its repeated displays add all
    # of their votes together or none. Accumulate integer coefficients
    # before normalizing to avoid treating copies as independent draws.
    count = np.ones((1, len(numerator)), dtype=np.int64)
    for copies in weights:
        updated = np.zeros((len(count) + copies, len(numerator)), dtype=np.int64)
        updated[:-copies] += count * (denominator - numerator)
        updated[copies:] += count * numerator
        count = updated
    total = denominator ** len(weights)
    np.testing.assert_array_equal(count.sum(0), total)
    return count / total


def _estimate(strength, weights):
    n = sum(weights)
    drift = _distribution(weights, np.array([0, 1]), 4)
    reliability = _distribution(weights, _HITS, 20)
    counts = np.arange(n + 1)
    # Exact comparison after cancelling the common smoothing denominator.
    threshold = np.maximum(n - 2 * counts, 0)[:, None] * strength[..., None, None]
    accepted = 2 * counts - n >= threshold
    return np.einsum("...ij,id,jq->...dq", accepted, drift, reliability, optimize=True)


def _accept(margins):
    strength = np.minimum(1.0, np.abs(margins))
    result = np.empty((*strength.shape, 2, 5, 8))
    result[..., 0] = _estimate(strength, (1, 1, 1))
    result[..., 1] = _estimate(strength, (8, 3, 1))
    result[..., 2] = 1.0
    result[..., 3] = _estimate(strength, (4, 4, 4))
    result[..., 4] = _estimate(strength, (1,) * 12)
    # Only the past audit reliability changes in these two controls.
    result[..., 5:7] = result[..., ::-1, :2]
    result[..., 7] = _estimate(strength, (2, 1, 1))
    return np.clip(result, 0.0, 1.0)


def reconstruct(x):
    shape = (2, 64, 2, 2, 3)
    margins = _numeric(x["margins"], shape)
    vote = _votes(x["vote"], shape)
    output = _votes(x["output"], (64, 2))
    order = _priority(margins)
    _check({"order": x["order"]}, {"order": order})
    accept = _accept(margins)
    old, fresh = _branches(vote, output)
    # Evaluate the two possible audit locations separately. Only the
    # audited side can have its old decision replaced by the new answer.
    sums = np.zeros((2, 64, 2, 3, 2, 5, 8, 5))
    for q, r in np.ndindex(2, 2):
        p = (1 + order[:, :, :, q, r, :, None, None, None]) / 2
        left = old[:, :, :, q, ..., None, :]
        right = old[:, _NEXT][:, :, :, r, ..., None, :]
        a = accept[:, :, :, q]
        b = accept[:, _NEXT][:, :, :, r]
        checked_left = left + a[..., None] * (fresh[:, :, :, q, ..., None, :] - left)
        checked_right = right + b[..., None] * (
            fresh[:, _NEXT][:, :, :, r, ..., None, :] - right
        )
        # Pair probabilities are conditional on which side was selected.
        sums[..., :4] += p[..., None] * _combine(checked_left, right)
        sums[..., :4] += (1 - p[..., None]) * _combine(left, checked_right)
        sums[..., 4] += p * a + (1 - p) * b
    groups = (
        sums.reshape(2, 16, 4, 2, 3, 2, 5, 8, 5)
        .sum((2, 3))
        .transpose(0, 1, 3, 4, 2, 5, 6)
        / 32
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
    import rtm_repair_memofieldcheck_policy as prior
    import rtm_repair_memofieldrepeat_policy as p

    sources = (7810, 7816, 7817)
    paths = (prior.file(7810, "policy"), p.file(7816, "policy"), p.file(7817, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7818,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Count audit events with their displayed multiplicities by integer polynomial convolution. Mix retained and replacement outcomes only on the selected side and verify family means.",
    }
    if save:
        p.io.save(p.file(7818, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
