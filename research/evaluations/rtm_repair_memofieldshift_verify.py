"""R7821. Replay a possible historical change by enumerating rate pairs."""

from math import comb

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofieldaudit_verify import _branches, _combine
from rtm_repair_memofieldcheck_verify import _NEXT, _priority
from rtm_repair_memointent_verify import _numeric
from rtm_repair_memowhichside_verify import _votes


def _posterior(old, recent):
    # Grid rates are integers over 40. Give each of the 441 independent
    # pairs one prior ticket, and each of the 21 common-rate pairs 21
    # extra tickets. The model priors thus have exactly equal total mass.
    common = separate = common_q = separate_q = 0
    for u in range(20, 41):
        history = u**old * (40 - u) ** (8 - old)
        for v in range(20, 41):
            weight = history * v**recent * (40 - v) ** (4 - recent)
            separate += weight
            separate_q += weight * v
            if u == v:
                common += 21 * weight
                common_q += 21 * weight * v
    return (
        (common_q + separate_q) / (40 * (common + separate)),
        common_q / (40 * common),
        separate_q / (40 * separate),
    )


def _history():
    boundary = np.empty((45, 8))
    mass = np.empty((45, 2, 5))
    for i, j in np.ndindex(9, 5):
        mix, shared, split = _posterior(int(i), int(j))
        # A policy independent of the margin can be encoded by 0 or 1
        # since the past-record confidence is in [1/2,1].
        row = 5 * i + j
        boundary[row] = (
            mix,
            (i + j + 1) / 14,
            (j + 1) / 6,
            1,
            (i + 1) / 10,
            shared,
            split,
            int(j >= 3),
        )
        for regime in (0, 1):
            for col, q in enumerate(range(11, 20, 2)):
                before = 30 - q if regime else q
                older = comb(8, i) * before**i * (20 - before) ** (8 - i)
                newer = comb(4, j) * q**j * (20 - q) ** (4 - j)
                mass[row, regime, col] = older * newer / 20**12
    np.testing.assert_allclose(mass.sum(0), 1.0, atol=1e-14, rtol=0)
    return 2 * boundary - 1 + 1e-12, mass


def _accept(margins):
    cutoff, mass = _history()
    strength = np.minimum(1.0, np.abs(margins)).reshape(-1, 1, 1)
    result = np.zeros((2, strength.size, 2, 5, 8))
    for k in range(13):
        # 1 - 2 min(1/2, (k+1)/14), after smoothing the common drift rate.
        take = cutoff >= strength * (max(0, 6 - k) / 7)
        by_quality = np.einsum("xnp,nsq->sxqp", take, mass, optimize=True)
        if k == 0:
            result[:, :, 0] = by_quality
        result[:, :, 1] += by_quality * (comb(12, k) * 3 ** (12 - k) / 4**12)
    return np.clip(result, 0, 1).reshape(2, *margins.shape, 2, 5, 8)


def _scores(old, fresh, order, accept):
    total = np.zeros((2, 64, 2, 3, 2, 5, 8, 5))
    for q, r in np.ndindex(2, 2):
        check = (1 + order[:, :, :, q, r, :, None, None, None]) / 2
        a = check * accept[:, :, :, q]
        b = (1 - check) * accept[:, _NEXT][:, :, :, r]
        left = old[:, :, :, q]
        right = old[:, _NEXT][:, :, :, r]
        base = _combine(left, right)
        gain_left = _combine(fresh[:, :, :, q], right) - base
        gain_right = _combine(left, fresh[:, _NEXT][:, :, :, r]) - base
        total[..., :4] += (
            base[..., None, :]
            + a[..., None] * gain_left[..., None, :]
            + b[..., None] * gain_right[..., None, :]
        )
        total[..., 4] += a + b
    return (
        total.reshape(2, 16, 4, 2, 3, 2, 5, 8, 5)
        .sum((2, 3))
        .transpose(0, 1, 3, 4, 2, 5, 6)
        / 32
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
    groups = np.stack([_scores(old, fresh, order, a) for a in accept])
    overall = groups.mean(2)
    return accept, {
        "groups": groups,
        "overall": overall,
        "summary": overall.mean((2, 3)),
    }


def verify(x, z, y):
    accept, metrics = reconstruct(x)
    _check({"accept": z["accept"]}, {"accept": accept})
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memofieldcheck_policy as prior
    import rtm_repair_memofieldshift_policy as p

    sources = (7810, 7819, 7820)
    paths = (prior.file(7810, "policy"), p.file(7819, "policy"), p.file(7820, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7821,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Rebuild posterior means from 441 integer prior pairs with additional mass on the common-rate diagonal. Integrate the three audit counts and replay both audit regimes.",
    }
    if save:
        p.io.save(p.file(7821, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
