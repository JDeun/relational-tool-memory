"""R7637. Replay the component odd in both memory edits."""

import numpy as np
from rtm_repair_apimemo_verify import _check


def _margins(r):
    logits, dot = np.asarray(r["logits"]), np.asarray(r["dot"])
    if (
        logits.shape != (4, 4, 4, 512, 2)
        or dot.shape != (4, 512)
        or any(v.dtype.kind != "f" or not np.isfinite(v).all() for v in (logits, dot))
    ):
        raise ValueError("Invalid four-sign replay")
    # Difference along the right sign for each left sign, then difference
    # those two responses. This cancels functions of either edit alone.
    pp, pm, mp, mm = np.moveaxis(logits.astype(np.float64, copy=False), 2, 0)
    odd = ((pp - pm) - (mp - mm)) / 4
    gaps = odd[..., 0] - odd[..., 1]
    paired = gaps[..., ::2] - gaps[..., 1::2]
    # Dot products are saved as a single A logit paired with its negative.
    a = dot.astype(np.float64, copy=False)
    direct = 2 * (a[:, ::2] - a[:, 1::2])
    margins = np.concatenate([paired, direct[:, None, :]], axis=1)
    if not np.isfinite(margins).all():
        raise ValueError("Nonfinite signed contrast")
    return margins.transpose(2, 0, 1).reshape(32, 8, 4, 5)


def decisions(d, x, raw):
    np.testing.assert_array_equal(d["sign"], [(1, 1), (1, -1), (-1, 1), (-1, -1)])
    np.testing.assert_array_equal(d["scale"], 0.05)
    prior = np.asarray(x["vote"])
    if (
        len(raw) != 2
        or prior.shape != (2, 32, 8, 4, 14)
        or prior.dtype.kind != "i"
        or not np.isin(prior, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid original decisions or model count")
    vote = np.empty((2, 32, 8, 4, 11), np.int8)
    vote[..., [1, 2, 3, 6, 7, 8]] = prior[..., [0, 1, 8, 3, 4, 5]]
    for model, r in enumerate(raw):
        margins = _margins(r)
        vote[model][..., [0, 4, 9, 10, 5]] = np.where(
            abs(margins) <= 1e-12, 0, np.sign(margins)
        )
    return vote


def recount(vote):
    if (
        vote.shape != (2, 32, 8, 4, 11)
        or vote.dtype.kind != "i"
        or not np.isin(vote, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid signed votes")
    groups = np.zeros((2, 8, 11), np.int64)
    language = np.zeros((2, 2, 11), np.int64)
    for context, (lang, lf, rf) in enumerate(np.ndindex(2, 2, 2)):
        for world, (left, right) in enumerate(np.ndindex(2, 2)):
            target = 1 if (left ^ lf) == (right ^ rf) else -1
            half = 1 + target * vote[:, :, context, world]
            groups += half.reshape(2, 8, 4, 11).sum(2)
            language[:, lang] += half.sum(1)
    np.testing.assert_array_equal(groups.sum(1), language.sum(1))
    return {
        "expected": language.sum(1) / (2 * 32 * 8 * 4),
        "groups": groups / (2 * 4 * 8 * 4),
        "language": language / (2 * 32 * 4 * 4),
    }


def verify(d, x, raw, z, y):
    vote = decisions(d, x, raw)
    _check({"vote": z["vote"]}, {"vote": vote})
    result = recount(vote)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memojoin_policy as prior
    import rtm_repair_memoodd_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7632])
    x = io.load(prior.DEST, pins[7626])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7633)]
    z = io.load(src.file(7635, "policy"), pins[7635])
    y = io.load(src.file(7636, "score"), pins[7636])
    return {
        "run": 7637,
        "registration": src.REG,
        "sources": [pins[n] for n in (7626, 7632, 7633, 7634, 7635, 7636)],
        "layout": "Reconstruct four signed contrasts and dot-product predictions alongside six fixed controls. Recount parity accuracy for each operation group and language.",
    }, verify(d, x, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memoodd_data as src

    src.io.save(src.file(7637, "verify"), *report())
