"""R7785. Independent marginalization of changes on unverified tool records."""

import numpy as np
from rtm_repair_apimemo_verify import _check

_READERS = (0, 1, 2, 4, 6)
_PRIOR = (1, 0, 3, 5, 3)


def _votes(a, shape):
    a = np.asarray(a)
    if a.shape != shape or a.dtype.kind != "i" or a.min() < -1 or a.max() > 1:
        raise ValueError("Malformed input decisions")
    return a


def _priorities(d):
    votes = _votes(d["vote"], (2, 4, 1024, 2, 8))
    margins = np.asarray(d["margins"])
    if (
        margins.shape != votes.shape
        or margins.dtype.kind != "f"
        or not np.isfinite(margins).all()
    ):
        raise ValueError("Invalid confidence values")
    own = np.take(votes, _READERS, axis=-1)
    conflict = (own != np.take(votes, _PRIOR, axis=-1)).astype(np.int8)
    scale = abs(np.take(margins, _READERS, axis=-1))
    left, right = scale[..., 0, :], scale[..., 1, :]
    high = (left > right).astype(np.int8) - (left < right).astype(np.int8)
    priority = conflict[..., 0, :] - conflict[..., 1, :]
    order = np.stack((np.zeros_like(high), high, -high, priority), axis=-1)
    return own, order


def _effects(votes, reference):
    # Oriented signs for each *observed* world. Only S sees the final
    # display reversal in addition to the two tool-specific permutations.
    world = np.arange(4)[:, None]
    row = np.arange(1024)[None, :]
    first = 1 - 2 * ((world >> 1) ^ ((row >> 2) & 1))
    second = 1 - 2 * ((world & 1) ^ ((row >> 1) & 1))
    joint = first * second * (1 - 2 * (row & 1))
    return (
        votes[..., 0, :] * first[..., None],
        votes[..., 1, :] * second[..., None],
        reference * joint,
    )


def _conditional(effects, checked):
    left, right, joint = effects
    # The expected true sign given an unchecked record is 3/4 - 1/4
    # times its observed sign. Checking fixes the true sign exactly.
    l_scale = 1 if checked & 2 else 0.5
    r_scale = 1 if checked & 1 else 0.5
    a = (1 + l_scale * left) / 2
    b = (1 + r_scale * right) / 2
    both = a * b
    neither = (1 - a) * (1 - b)
    s = (1 + l_scale * r_scale * joint) / 2
    points = np.stack(
        (
            (a + b) / 2,
            both,
            neither,
            both + neither,
            np.broadcast_to(s[..., None], both.shape),
        ),
        axis=-1,
    )
    # Integrate possible observations on each purchased side independently.
    # Unchecked sides were marginalized above, without changing the vote index.
    for bit in (1, 2):
        if checked & bit:
            points = (3 * points + points[:, np.arange(4) ^ bit]) / 4
    return points


def reconstruct(ref, d):
    votes, order = _priorities(d)
    reference = _votes(ref["vote"], (2, 4, 1024, 37))[..., 0]
    effects = _effects(votes, reference)
    neither, right, left, both = (_conditional(effects, m) for m in range(4))
    uniform = (left + right) / 2
    selected = (
        uniform[..., None, :] + order[..., None] * ((left - right) / 2)[..., None, :]
    )
    scores = np.concatenate(
        (neither[..., None, :], selected, both[..., None, :]), axis=-2
    )
    groups = scores.reshape(2, 4, 16, 64, 5, 6, 5).mean((1, 3))
    return order, {"groups": groups, "overall": scores.mean((1, 2))}


def verify(ref, d, z, y):
    order, metrics = reconstruct(ref, d)
    _check({"order": z["order"]}, {"order": order})
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memoeditmap_data as base
    import rtm_repair_memofixedref_data as prev
    import rtm_repair_memowhichside_policy as p

    sources = (7774, 7780, 7783, 7784)
    paths = (
        base.file(7774, "policy"),
        prev.file(7780, "policy"),
        p.file(7783, "policy"),
        p.file(7784, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7785,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Rank checks from past votes and absolute margins. Marginalize unverified signs analytically, mix checked records across possible response worlds and compare five metrics for each policy.",
    }
    if save:
        p.io.save(p.file(7785, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
