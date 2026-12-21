"""R6500. Match expected rereads or expected additional prompt tokens."""

import numpy as np
import rtm_repair_directive_score as score

p = score.p
io = p.io
PINS = p.PINS
DEST = p.data.file(6500, "budget")
COLS = ("action", "reportFalseOpen", "generalFalseOpen", "balanced")


def metrics(gate):
    view = gate.reshape(*gate.shape[:-1], 5, 24).sum(-1)
    a = view[..., :2].sum(-1)
    r = view[..., 2:4].sum(-1)
    return np.stack([a, r, view[..., 4], 0.5 + (a - r) / 96], -1)


def compare(first, both, review, extra):
    if np.min(extra) <= 0:
        raise ValueError("Nonpositive token count")
    n = review.sum(-1)
    price = (review * extra).sum(-1)
    probabilities = np.stack([n / review.shape[-1], price / extra.sum(-1)], -1)
    expected = (
        first[:, None] * (1.0 - probabilities[..., None])
        + both[:, None] * probabilities[..., None]
    )
    select = np.where(review, both, first)
    all_gates = np.concatenate(
        [select[:, None], expected, first[:, None], both[:, None]], 1
    )
    out = metrics(all_gates)
    best = out[:, 1:4, 3].max(1)
    check = np.stack(
        [
            out[:, 0, 3] - best >= 0.02 - 1e-12,
            n <= review.shape[-1] * 0.35 + 1e-12,
            out[:, 0, 1] <= out[:, 3, 1],
            out[:, 0, 2] <= out[:, 3, 2],
        ],
        -1,
    )
    return {
        "expected": out,
        "prob": probabilities,
        "count": n,
        "price": price,
        "check": check,
    }


def ordered(a, k):
    ix = np.r_[k["ix"].ravel(), np.arange(96, 120)]
    return tuple(
        x[..., ix]
        for x in (a["open"][:, 1], a["open"][:, 2], a["review"], a["tokens"][:, 1])
    )


def report():
    u = io.load(p.DEST, PINS[6497])
    k = io.load(score.DEST, PINS[6498])
    arrays = ordered(u, k)
    result = compare(*arrays)
    np.testing.assert_allclose(
        result["expected"][:, 0, 3], k["rate"][:, 0, 3], atol=1e-12, rtol=0
    )
    np.testing.assert_array_equal(
        u["open"][:, 0], np.where(u["review"], u["open"][:, 2], u["open"][:, 1])
    )
    costs = np.column_stack(
        [
            u["tokens"][:, 0].sum(-1),
            result["price"],
            u["tokens"][:, 1].sum(-1),
            u["fullTokens"].sum(-1),
        ]
    )
    return {
        "run": 6500,
        "registration": p.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[n] for n in (6497, 6498)],
        "columns": COLS,
        "layout": "Model, selective, random by expected count, random by expected tokens, first, both. Two orders per read. Costs charge first, selective extra, all extra, and common full prompt tokens separately. Canonical action computations excluded. Expected cost matching, not a per-sequence cap.",
    }, {**result, "tokens": costs}


if __name__ == "__main__":
    io.save(DEST, *report())
