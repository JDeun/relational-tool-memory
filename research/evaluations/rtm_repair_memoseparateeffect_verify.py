"""R7959. Joint audit and response mass for changed returns and decision effects."""

from math import comb

import numpy as np
from rtm_repair_apimemo_verify import _check

_RATES = ((5, 2), (2, 5), (9, 1), (1, 9), (4, 4))


def _joint():
    # Index each audit pair directly. Each of the five rate scenarios has
    # the same denominator for its 24 audits and two observed versions.
    def counts(n):
        return [comb(12, k) * n**k * (20 - n) ** (12 - k) for k in range(13)]

    total = np.zeros((2, 2, 2, 169), dtype=object)
    for e, f in _RATES:
        audit = np.array([u * v for u in counts(e) for v in counts(f)], dtype=object)
        for truth, h, b in np.ndindex(2, 2, 2):
            old = 20 - e if h == truth else e
            new = 20 - f if b == truth else f
            total[truth, h, b] += old * new * audit
    denom = 2 * len(_RATES) * 20**26
    if total.sum() != denom:
        raise ArithmeticError("Missing probability mass")
    return total.astype(float) / float(denom)


def _eligible(d):
    rows = np.asarray(d["runs"])
    if rows.shape != (64, 3, 3):
        raise ValueError("Expected two records and one query per tool")
    available = rows[:, :2, 1] != rows[:, :2, 2]
    if not np.array_equal(np.sort(available.sum(1)), np.repeat([1, 2], 32)):
        raise ValueError("Expected 32 tools in each collision group")
    return np.stack((available, available[:, ::-1]), axis=1)


def _totals(d, z, a, enabled):
    votes = z["vote"][..., 0]
    if votes.shape != (2, 3, 64, 2, 2, 2) or not np.isin(votes, (-1, 0, 1)).all():
        raise ValueError("Unexpected internal votes")
    choice = a["choice"]
    if choice.shape != (2, 169, 64, 2, 2, 2, 5) or not np.isin(choice, (0, 1, 2)).all():
        raise ValueError("Unexpected action tickets")
    profile = np.array(
        [
            0 if i > j + 1 else 2 if j > i + 1 else 1
            for i in range(13)
            for j in range(13)
        ]
    )
    np.testing.assert_array_equal(a["profile"], profile)
    np.testing.assert_array_equal(a["rates"], np.array(_RATES) / 20)
    np.testing.assert_array_equal(choice[..., 1], 1)
    weights = _joint()
    totals = np.zeros((2, 64, 2, 5, 3))
    for truth, h, b in np.ndindex(2, 2, 2):
        for p in range(3):
            mask = profile == p
            mass = weights[truth, h, b, mask]
            # Integrate both sides directly to keep zero opportunity exact.
            ticket = choice[..., h, b, :][:, mask]
            past = np.einsum("i,mitop->mtop", mass, ticket) / 2
            recent = np.einsum("i,mitop->mtop", mass, 2 - ticket) / 2
            before = votes[:, p, :, :, h, b].astype(float)
            for slot, (u, v, prob) in enumerate(((truth, b, past), (h, truth, recent))):
                if (u, v) == (h, b):
                    continue
                changed = enabled[:, :, slot]
                # Repairing a label inside a collision cannot change the
                # observed value, the model inputs, or its internal vote.
                for name in ("testText", "testKey"):
                    if name in d:
                        np.testing.assert_array_equal(
                            d[name][:, :, h, b][~changed],
                            d[name][:, :, u, v][~changed],
                            err_msg=name,
                        )
                after = votes[:, p, :, :, u, v].astype(float)
                np.testing.assert_array_equal(
                    after[:, ~changed], before[:, ~changed], err_msg="collision vote"
                )
                delta = (after - before) * (0.5 - truth)
                totals[..., 0] += prob * changed[None, :, :, None]
                totals[..., 1] += prob * np.maximum(delta[..., None], 0)
                totals[..., 2] += prob * np.maximum(-delta[..., None], 0)
    return totals.mean(2)


def _decompose(rows, enabled):
    complete = enabled[:, 0].all(-1)
    values = np.stack(
        [rows.mean(1), rows[:, ~complete].mean(1), rows[:, complete].mean(1)], axis=1
    )
    c, g, l = np.moveaxis(values, -1, 0)
    effect = np.divide(g - l, c, out=np.zeros_like(c), where=c > 0)
    stats = np.concatenate((values, effect[..., None]), axis=-1)
    # Walk from random to the primary rule in each possible order. Average
    # the two paths so their sum exactly recovers the difference in net gains.
    c1, c0 = c[..., 0], c[..., 1]
    b1, b0 = effect[..., 0], effect[..., 1]
    start, end = c0 * b0, c1 * b1
    alternate1, alternate2 = c1 * b0, c0 * b1
    opportunity = ((alternate1 - start) + (end - alternate2)) / 2
    quality = ((end - alternate1) + (alternate2 - start)) / 2
    return {"stats": stats, "terms": np.stack((opportunity, quality), axis=-1)}


def verify(d, z, a, x, y):
    enabled = _eligible(d)
    _check({"eligible": x["eligible"]}, {"eligible": enabled})
    result = _decompose(_totals(d, z, a, enabled), enabled)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoseparateeffect_policy as p

    sources = (7945, 7948, 7951, 7957, 7958)
    paths = (
        p.src.DEST,
        p.src.file(7948, "policy"),
        p.parent.file(7951, "policy"),
        p.file(7957, "policy"),
        p.file(7958, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7959,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Rebuild exact joint audit and version probabilities. Validate changed returns, gains, losses, conditional effects and the two-order decomposition for all tools and each collision group.",
    }
    if save:
        p.io.save(p.file(7959, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
