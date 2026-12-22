"""R7676. Check swaps, parity decisions and unpaired responses from raw logits."""

import numpy as np
import rtm_repair_memonumeric_verify as prior
from rtm_repair_apimemo_verify import _check
from rtm_repair_memojoin_verify import _paired

_EPS = 1e-12


def _sign(gap):
    if not np.isfinite(gap).all():
        raise ValueError("Invalid choice margin")
    return np.where(abs(gap) <= _EPS, 0, np.sign(gap)).astype(np.int8)


def decisions(d, raw):
    base, accuracy, brier = prior.decisions(d, raw)
    vote = np.empty((2, 64, 8, 4, 20), np.int8)
    vote[..., :18] = base
    for m, r in enumerate(raw):
        fixed = _paired(r["fixedLogits"], (4, 1024, 2))
        off = _paired(r["off"], (1024, 2))
        for col, margin in ((18, fixed - off), (19, fixed)):
            vote[m, ..., col] = _sign(margin.T.reshape(64, 8, 4))
    return vote, accuracy, brier


def _single(raw):
    # Keep the two A/B orders separate. Neither opposite displays nor off
    # scores enter the response to an individual question.
    earned = np.zeros((2, 3), np.int64)
    rows = np.asarray(list(np.ndindex(64, 2, 2, 2, 2)))
    swap = rows[:, 2] ^ rows[:, 3] ^ rows[:, 4]
    for m, r in enumerate(raw):
        for col, logits in enumerate(
            (r["logits"][:, 0], r["logits"][:, 7], r["fixedLogits"])
        ):
            x = np.asarray(logits, dtype=np.float64)
            chosen = _sign(x[..., 0] - x[..., 1])
            for w, (a, b) in enumerate(np.ndindex(2, 2)):
                truth = 1 - 2 * (a ^ b ^ swap)
                earned[m, col] += (1 + truth * chosen[w]).sum()
    return earned / (2 * 4 * 1024)


def recount(vote):
    if (
        vote.shape != (2, 64, 8, 4, 20)
        or vote.dtype.kind != "i"
        or not np.isin(vote, (-1, 0, 1)).all()
    ):
        raise ValueError("Unexpected two-tool vote panel")
    # Axes here are model, item, language, display permutation, world, reader.
    parity = np.array([1, -1, -1, 1], dtype=np.int8)
    canonical = (
        vote.reshape(2, 64, 2, 4, 4, 20) * parity[None, None, None, :, None, None]
    )
    different = (canonical != canonical[:, :, :, :1]).any(axis=3)
    inconsistent = different.mean((1, 2, 3))
    points = (1 + canonical * parity[None, None, None, None, :, None]) / 2
    case = points.mean((3, 4))
    language = case.mean(1)
    groups = case.reshape(2, 16, 4, 2, 20).mean((2, 3))
    domain = case.reshape(2, 2, 32, 2, 20).mean((2, 3))
    result = {
        "expected": case.mean((1, 2)),
        "domain": domain,
        "groups": groups,
        "language": language,
        "inconsistent": inconsistent,
    }
    # Check that collapsing orders reproduces the original independent
    # half-point tally for all eighteen shared columns.
    old = prior.recount(vote[..., :18])
    _check({k: result[k][..., :18] for k in old}, old)
    return result


def verify(d, raw, z, y):
    vote, acc, brier = decisions(d, raw)
    _check({"vote": z["vote"]}, {"vote": vote})
    result = dict(recount(vote), sideAccuracy=acc, brier=brier, single=_single(raw))
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memosymmetry_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7671])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7672)]
    z = io.load(src.file(7674, "policy"), pins[7674])
    y = io.load(src.file(7675, "score"), pins[7675])
    return {
        "run": 7676,
        "registration": src.REG,
        "sources": [pins[n] for n in range(7671, 7676)],
        "layout": "Recover twenty paired decisions and canonical consistency across four option permutations. Independently count all single-display answers for three training conditions.",
    }, verify(d, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memosymmetry_data as src

    src.io.save(src.file(7676, "verify"), *report())
