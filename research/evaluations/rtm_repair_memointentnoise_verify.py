"""R7803. Enumerate noisy replacements and remaining version errors."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memointentcheck_verify import _NEXT, _observed, _table

_QUALITY = (11, 13, 15, 17, 19)
_DRIFT = (0.0, 0.25)


def _accept(margins):
    strength = np.minimum(1.0, abs(margins[..., :3].astype(np.float64)))
    out = np.empty((*strength.shape, 2, 5, 6), bool)
    for i, rate in enumerate(_DRIFT):
        current = (1 + (1 - 2 * rate) * strength) / 2
        for j, n in enumerate(_QUALITY):
            actions = out[..., i, j, :]
            actions[..., 0] = n / 20 >= current
            actions[..., 1] = True
            actions[..., 2] = False
            actions[..., 3] = n / 20 >= (1 + strength) / 2
            actions[..., 4] = (30 - n) / 20 >= current
            actions[..., 5] = n >= 15
    return out


def _counts(order, wrong, drift, quality, accept):
    # Two tickets represent the checked side, twenty tickets per tool
    # represent a possible old or new version. Only the checked side can
    # substitute a new report, and refusal retains its entire old law.
    miss = np.rint(20 * ((1 - drift) * wrong + drift * (1 - wrong))).astype(np.int64)
    left = miss[:, :, :, :, None, :, None]
    right = miss[:, _NEXT, :, None, :, :, None]
    take_left = (1 + order[..., None]) * accept[:, :, :, :, None, :, :]
    take_right = (1 - order[..., None]) * accept[:, _NEXT, :, None, :, :, :]
    keep = 2 - take_left - take_right
    counts = np.empty((*order.shape, 6, 4), np.int64)
    for err in range(4):
        a = left if err & 2 else 20 - left
        b = right if err & 1 else 20 - right
        fresh_a = 20 - quality if err & 2 else quality
        fresh_b = 20 - quality if err & 1 else quality
        counts[..., err] = (
            keep * a * b + take_left * fresh_a * b + take_right * a * fresh_b
        )
    np.testing.assert_array_equal(counts.sum(-1), 800)
    taken = (take_left + take_right).mean((2, 3, 4)) / 2
    return counts.sum((3, 4)), taken


def reconstruct(ref, d, m, prior):
    order, wrong = _observed(m)
    _check({"order": prior["order"]}, {"order": order})
    table = _table(ref, d)
    accept = _accept(m["margins"])
    groups = np.empty((2, 16, 2, 5, 3, 6, 2, 5))
    for i, drift in enumerate(_DRIFT):
        for j, q in enumerate(_QUALITY):
            counts, taken = _counts(
                order[..., :3], wrong[..., :3], drift, q, accept[..., i, j, :]
            )
            # Four independent request combinations and two matched languages.
            scores = np.empty((2, 64, 3, 6, 2, 5))
            scores[..., :4] = np.einsum("milrpw,milwbk->mirpbk", counts, table) / (
                800 * 4 * 2
            )
            scores[..., 4] = taken[..., None]
            groups[:, :, i, j] = scores.reshape(2, 16, 4, 3, 6, 2, 5).mean(2)
    overall = groups.mean(1)
    return accept, {
        "groups": groups,
        "overall": overall,
        "summary": overall.mean((1, 2)),
    }


def verify(ref, d, m, prior, z, y):
    accept, metrics = reconstruct(ref, d, m, prior)
    _check({"accept": z["accept"]}, {"accept": accept})
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memoeditmap_data as base
    import rtm_repair_memofixedref_data as prev
    import rtm_repair_memointentcheck_policy as check
    import rtm_repair_memointentmix_policy as mix
    import rtm_repair_memointentnoise_policy as p

    sources = (7774, 7780, 7792, 7795, 7801, 7802)
    paths = (
        base.file(7774, "policy"),
        prev.file(7780, "policy"),
        mix.file(7792, "policy"),
        check.file(7795, "policy"),
        p.file(7801, "policy"),
        p.file(7802, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7803,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Verify all six acceptance decisions. Count retained and replaced errors on an integer grid and combine each residual version pattern with its own output scores.",
    }
    if save:
        p.io.save(p.file(7803, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
