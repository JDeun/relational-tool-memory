"""R7875. Reconstruct additive margins and per-instance gains and losses."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values
from rtm_repair_memorevise_verify import _paired, _vote


def _policy(raw, z):
    if len(raw) != 2:
        raise ValueError("Expected two backbones")
    margins = _values(z["margins"], (2, 64, 2, 2, 2, 15)).copy()
    for i, r in enumerate(raw):
        logits = _values(r["logits"], (64, 2, 2, 2, 2, 12, 2))
        margins[i, ..., :12] = _paired(logits)
    _check(
        {key: z[key] for key in ("margins", "vote")},
        {"margins": margins, "vote": _vote(margins)},
    )
    # Each ablated path already includes the base response. Recombine
    # only its deviation from that common response, then restore one copy.
    base = margins[..., [7]]
    left = margins[..., [10, 8]] - base
    right = margins[..., [11, 9]] - base
    extra = base + left + right
    return {
        "extra": extra,
        "residual": margins[..., [0, 10]] - extra,
        "vote": _vote(np.concatenate((margins, extra), axis=-1)),
    }


def _scores(votes):
    regimes = np.array([[0, 0], [5, 2], [2, 5], [5, 5]])
    groups = np.zeros((2, 16, 4, 17), dtype=np.int64)
    flips = np.zeros((2, 16, 4, 5, 2), dtype=np.int64)
    for t, j, h, b in np.ndindex(2, 2, 2, 2):
        # Count half-points before combining cases. A gain on one tool
        # cannot cancel a loss on a different tool in the flip counts.
        choice = votes[:, :, j, h, b]
        points = 2 * (choice == 1 - 2 * t) + (choice == 0)
        delta = points[..., [0, 0, 0, 10, 0]] - points[..., [10, 11, 15, 16, 4]]
        paired = np.stack((delta.clip(min=0), (-delta).clip(min=0)), axis=-1)
        tickets = np.where([h != t, b != t], regimes, 20 - regimes).prod(1)
        groups += points.reshape(2, 16, 4, 17).sum(2)[:, :, None, :] * tickets[:, None]
        flips += (
            paired.reshape(2, 16, 4, 5, 2).sum(2)[:, :, None, :, :]
            * tickets[:, None, None]
        )
    # Two truths and two orders per tool, four tools per family, 400
    # tickets per observation pair and two half-points per correct answer.
    groups = groups / 12800
    return {"groups": groups, "summary": groups.mean((1, 2)), "flips": flips / 12800}


def verify(raw, z, x, y):
    policy = _policy(raw, z)
    _check({k: x[k] for k in policy}, policy)
    result = _scores(policy["vote"])
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memorevisejoint_policy as p

    sources = (7859, 7860, 7861, 7873, 7874)
    paths = (
        p.src.file(7859, "qwen"),
        p.src.file(7860, "gemma"),
        p.src.file(7861, "policy"),
        p.DEST,
        p.file(7874, "score"),
    )
    q, g, z, x, y = (
        p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True)
    )
    result = verify((q, g), z, x, y)
    meta = {
        "run": 7875,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Rebuild the paired neural scores and combine deviations from the common native margin. Enumerate every error pattern to recount expected per-case gains and losses in half-points.",
    }
    if save:
        p.io.save(p.file(7875, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
