"""R7646. Independent parity, side classification and probability checks."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memojoin_verify import _paired

_EPS = 1e-12


def _cosine(features):
    f = np.asarray(features, dtype=np.float64)
    if (
        f.ndim != 5
        or f.shape[:4] != (64, 2, 2, 2)
        or not f.shape[4]
        or not np.isfinite(f).all()
    ):
        raise ValueError("Invalid side features")
    delta = f[:, :, 1, 0] - f[:, :, 1, 1]
    side = (f[:, :, 0] * delta[:, :, None]).sum(-1)
    product = np.column_stack(
        [side[:, 0, a] * side[:, 1, b] for a, b in np.ndindex(2, 2)]
    )
    return product


def _side(logit):
    x = np.asarray(logit)
    if x.shape != (4, 2, 1024, 2) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Unexpected side logits")
    x = x.astype(np.float64, copy=False)
    # The two answer orders have the same target for each individual tool,
    # even though they have opposite targets for the final A/B decision.
    flip = np.asarray(list(np.ndindex(64, 2, 2, 2, 2)))[:, 2:4]
    rules = np.asarray(list(np.ndindex(2, 2)))
    first = rules[:, None, None, :] == flip[None, None, :, :]
    decay = np.exp(-abs(x))
    prob = np.where(x >= 0, 1 / (1 + decay), decay / (1 + decay))
    accuracy = np.where(abs(x) <= _EPS, 0.5, (x > 0) == first).mean((0, 2, 3))
    brier = ((prob - first) ** 2).mean((0, 2, 3))
    oriented = 2 * prob[:, 0] - 1
    product = oriented[:, :, 0] * oriented[:, :, 1]
    return (product[:, ::2] + product[:, 1::2]) / 2, accuracy, brier


def _independence(r):
    for k in (0, 1):
        for side, (a, b) in enumerate(((2 * k, 2 * k + 1), (k, k + 2))):
            np.testing.assert_array_equal(
                r["logits"][a, side + 1], r["logits"][b, side + 1]
            )
            np.testing.assert_array_equal(
                r["sideLogit"][a, :, :, side], r["sideLogit"][b, :, :, side]
            )


def decisions(d, raw):
    if len(raw) != 2:
        raise ValueError("Expected both models")
    positional = _cosine(d["testPhi"])
    original = _cosine(d["oldPhi"])
    vote = np.empty((2, 64, 8, 4, 17), np.int8)
    accuracy = np.empty((2, 2))
    brier = np.empty_like(accuracy)
    for model, r in enumerate(raw):
        baseline = _paired(r["off"], (1024, 2))
        paired = _paired(r["logits"], (4, 8, 1024, 2))
        direct, accuracy[model], brier[model] = _side(r["sideLogit"])
        _independence(r)
        for index, (item, lang, lf, rf) in enumerate(np.ndindex(64, 2, 2, 2)):
            context = 4 * lang + 2 * lf + rf
            off = baseline[index]
            both, left, right, ext, bilinear, episode, relation, noaux = paired[
                :, :, index
            ].T
            together = both - off
            separate = (left - off) + (right - off)
            # Raw feature rows are canonical. Displayed side logits already
            # include the two side flips, so do not flip their product.
            orientation = 1 if lf == rf else -1
            margins = np.column_stack(
                (
                    together,
                    noaux - off,
                    separate,
                    ext - off,
                    bilinear,
                    orientation * positional[item],
                    orientation * original[item],
                    direct[:, index],
                    episode - off,
                    relation - off,
                    together - separate,
                    left - off,
                    right - off,
                    np.full(4, off),
                    both,
                    noaux,
                    ext,
                )
            )
            if not np.isfinite(margins).all():
                raise ValueError("Invalid paired margin")
            vote[model, item, context] = np.where(
                abs(margins) <= _EPS, 0, np.sign(margins)
            )
    return vote, accuracy, brier


def recount(vote):
    if (
        vote.shape != (2, 64, 8, 4, 17)
        or vote.dtype.kind != "i"
        or not np.isin(vote, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid parity decisions")
    groups = np.zeros((2, 16, 17), np.int64)
    language = np.zeros((2, 2, 17), np.int64)
    for c, (lang, lf, rf) in enumerate(np.ndindex(2, 2, 2)):
        for w, (left, right) in enumerate(np.ndindex(2, 2)):
            target = 1 if (left ^ lf) == (right ^ rf) else -1
            credit = 1 + target * vote[:, :, c, w]
            language[:, lang] += credit.sum(1)
            groups += credit.reshape(2, 16, 4, 17).sum(2)
    np.testing.assert_array_equal(groups.sum(1), language.sum(1))
    groups = groups / (2 * 4 * 8 * 4)
    language = language / (2 * 64 * 4 * 4)
    if (groups[:, :, 11:14] != 0.5).any() or (language[:, :, 11:14] != 0.5).any():
        raise ValueError("Single-memory and off choices must be at chance")
    return {"expected": groups.mean(1), "groups": groups, "language": language}


def verify(d, raw, z, y):
    vote, accuracy, brier = decisions(d, raw)
    _check({"vote": z["vote"]}, {"vote": vote})
    result = dict(recount(vote), sideAccuracy=accuracy, brier=brier)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memoaux_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7641])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7642)]
    z = io.load(src.file(7644, "policy"), pins[7644])
    y = io.load(src.file(7645, "score"), pins[7645])
    return {
        "run": 7646,
        "registration": src.REG,
        "sources": [pins[n] for n in range(7641, 7646)],
        "layout": "Recover seventeen votes and all family and language accuracies. Check independence under opposite-rule changes and both tools' classification and Brier scores.",
    }, verify(d, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memoaux_data as src

    src.io.save(src.file(7646, "verify"), *report())
