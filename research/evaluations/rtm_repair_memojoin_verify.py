"""R7628. Independent two-memory decision and parity checks."""

import numpy as np
from rtm_repair_apimemo_verify import _check

_EPS = 1e-12


def _cosines(features):
    x = np.asarray(features, dtype=np.float64)
    if (
        x.ndim != 5
        or x.shape[:4] != (32, 2, 2, 2)
        or x.shape[-1] == 0
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid record and query features")
    # Inputs contain no presentation flips. Compare each observed history
    # with the two candidate outputs in canonical order.
    gap = (x[:, :, 0] * (x[:, :, 1, :1] - x[:, :, 1, 1:])).sum(axis=-1)
    return np.column_stack([gap[:, 0, a] * gap[:, 1, b] for a, b in np.ndindex(2, 2)])


def _paired(logits, shape):
    x = np.asarray(logits)
    if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Unexpected two-display trace")
    x = x.astype(np.float64, copy=False)
    ab = x[..., 0] - x[..., 1]
    return ab[..., ::2] - ab[..., 1::2]


def decisions(d, raw):
    if len(raw) != 2:
        raise ValueError("Expected two backbones")
    cosine = _cosines(d["testPhi"])
    old = _cosines(d["oldPhi"])
    vote = np.empty((2, 32, 8, 4, 14), np.int8)
    for m, r in enumerate(raw):
        base = _paired(r["off"], (512, 2))
        scores = _paired(r["logits"], (4, 7, 512, 2))
        # Verify the raw captures on each display, even if a difference
        # would disappear after forming the A-B margin.
        for rule in (0, 1):
            np.testing.assert_array_equal(
                r["logits"][2 * rule, 1], r["logits"][2 * rule + 1, 1]
            )
            np.testing.assert_array_equal(
                r["logits"][rule, 2], r["logits"][rule + 2, 2]
            )
        for row, (item, lang, lf, rf) in enumerate(np.ndindex(32, 2, 2, 2)):
            context = 4 * lang + 2 * lf + rf
            direction = 1 if lf == rf else -1
            off = base[row]
            both, left, right, external, bilinear, episode, relation = scores[
                :, :, row
            ].T
            primary = both - off
            separate = (left - off) + (right - off)
            # Flipping the final answer already changed the right edit in
            # the trace. Cosine products use one decision, without doubling.
            margins = np.column_stack(
                (
                    primary,
                    separate,
                    external - off,
                    bilinear,
                    direction * cosine[item],
                    direction * old[item],
                    episode - off,
                    relation - off,
                    primary - separate,
                    left - off,
                    right - off,
                    np.full(4, off),
                    both,
                    external,
                )
            )
            if not np.isfinite(margins).all():
                raise ValueError("Nonfinite margin")
            vote[m, item, context] = np.where(abs(margins) <= _EPS, 0, np.sign(margins))
    return vote


def recount(vote):
    if (
        vote.shape != (2, 32, 8, 4, 14)
        or vote.dtype.kind != "i"
        or not np.isin(vote, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid signed decisions")
    groups = np.zeros((2, 8, 14), np.int64)
    language = np.zeros((2, 2, 14), np.int64)
    for context, (lang, lf, rf) in enumerate(np.ndindex(2, 2, 2)):
        for world, (left, right) in enumerate(np.ndindex(2, 2)):
            target = 1 if (left == lf) == (right == rf) else -1
            observed = vote[:, :, context, world]
            credit = np.where(observed == 0, 1, 2 * (observed == target))
            language[:, lang] += credit.sum(1)
            groups += credit.reshape(2, 8, 4, 14).sum(2)
    if not (groups.sum(1) == language.sum(1)).all():
        raise ArithmeticError("Inconsistent population")
    # Every group and language has all four worlds at uniform mass.
    groups = groups / (2 * 4 * 8 * 4)
    language = language / (2 * 32 * 4 * 4)
    if not (groups[:, :, 9:12] == 0.5).all() or not (language[:, :, 9:12] == 0.5).all():
        raise ValueError("Unbalanced single-memory or off predictions")
    return {"expected": groups.mean(1), "groups": groups, "language": language}


def verify(d, raw, z, y):
    vote = decisions(d, raw)
    _check({"vote": z["vote"]}, {"vote": vote})
    result = recount(vote)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memojoin_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7623])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7624)]
    z = io.load(src.file(7626, "policy"), pins[7626])
    y = io.load(src.file(7627, "score"), pins[7627])
    return {
        "run": 7628,
        "registration": src.REG,
        "sources": [pins[n] for n in range(7623, 7628)],
        "layout": "Check independence of single-record logits and recover fourteen signed decisions. Recount all four equally weighted worlds by operation family and language.",
    }, verify(d, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memojoin_data as src

    src.io.save(src.file(7628, "verify"), *report())
