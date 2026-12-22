"""R7831. Value of an unseen probe response under the surviving hypotheses."""

import math
from ast import literal_eval
from collections import Counter
from fractions import Fraction

import numpy as np
import rtm_repair_memocalc_data as src
import rtm_repair_memocalc_feature as f

io, PINS = src.io, src.PINS
REG = "169d337cbdc29267a8314f8d686f2c83f3b7c1bf"
NEXT = np.roll(np.arange(64).reshape(16, 4), -1, axis=1).ravel()


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memocalcvalue-{label}.json"


DEST = file(7831, "policy")


def predict(x, group, expr):
    if group == 0:
        s = sum(x)
        n = len(x)
        return (
            *x,
            s,
            math.prod(x),
            min(x),
            max(x),
            max(x) - min(x),
            s // n,
            -(-s // n),
            n,
            len(set(x)),
            sum(t != 0 for t in x),
        )[expr]
    i, j = expr[:2]
    if group == 1:
        return f.ops(x[i], x[j])[expr[2]]
    _, _, k, a, b = expr
    first = f.ops(x[i], x[j])[a]
    if first is None:
        raise ValueError("Undefined probe")
    return f.ops(first, x[k])[b]


def valuation(observation, probe_input, question):
    # Deliberately omit the actual reply, other history and version ID.
    x, y = map(literal_eval, observation)
    new, a, b = map(literal_eval, question)
    probe = literal_eval(probe_input)
    if any(t <= 0 for t in probe) or len(x) != len(new) or len(x) != len(probe):
        raise ValueError("Expected positive probe, equal arity")
    survivors = f.matches(x, y)

    def histogram(answer):
        out = Counter()
        for group, matched in enumerate(f.matches(new, answer)):
            for expr in matched & survivors[group]:
                out[predict(probe, group, expr)] += 1
        return out

    left, right = histogram(a), histogram(b)
    na, nb = left.total(), right.total()
    if not na + nb:
        return Fraction(0), Fraction(1, 2), 0, 0, 0
    after = (left | right).total()
    return (
        Fraction(after - max(na, nb), na + nb),
        Fraction(min(na, nb), na + nb),
        na,
        nb,
        after,
    )


def priority(value, uncertain, m):
    if (
        value.shape != (64, 2)
        or uncertain.shape != (64, 2)
        or m.shape != (2, 64, 2, 10)
    ):
        raise ValueError("Invalid priorities")

    def compare(x):
        return np.sign(x[:, :, None] - x[NEXT, None, :]).astype(np.int8)

    first = compare(value)
    second = compare(uncertain)
    vo = np.where(first == 0, second, first)
    margin = np.sign(abs(m[:, NEXT, None]) - abs(m[:, :, :, None])).astype(np.int8)
    return np.stack(
        np.broadcast_arrays(
            vo[None, ..., None],
            np.zeros_like(margin),
            second[None, ..., None],
            margin,
            -vo[None, ..., None],
        ),
        -1,
    )


def policy(d, z):
    items = [
        valuation((row[0, 0], row[0, v + 1]), row[1, 0], tuple(row[2]))
        for row in d["runs"]
        for v in range(2)
    ]
    value, uncertain = (
        np.array([row[k] for row in items], dtype=object).reshape(64, 2) for k in (0, 1)
    )
    counts = np.array([row[2:] for row in items], int).reshape(64, 2, 3)
    h = counts[..., :2]
    direct = (h[..., 0] - h[..., 1]) / np.maximum(h.sum(-1), 1)
    margin = np.concatenate(
        [
            z["margins"][:, :, :, 0],
            np.broadcast_to(direct[None, ..., None], (2, 64, 2, 1)),
        ],
        -1,
    )
    order = priority(value, uncertain, margin)
    # Read checked outcomes only after the location choices are fixed.
    both = d["support"][:, :, [0, 2], 0].sum(-2)
    np.testing.assert_array_equal(h, both[:, :, 0])
    extra = np.sign(both[..., 0] - both[..., 1]).astype(np.int8)
    votes = np.concatenate(
        [
            z["vote"][:, :, :, [0, 2]],
            np.broadcast_to(extra[None, ..., None], (2, 64, 2, 2, 1)),
        ],
        -1,
    )
    return {
        "value": value.astype(float),
        "uncertain": uncertain.astype(float),
        "counts": counts,
        "order": order,
        "vote": votes,
    }


def report():
    return {
        "run": 7831,
        "registration": REG,
        "sources": [PINS[7822], PINS[7825]],
        "layout": "Expected gain, ambiguity, earlier counts and sum of conditional majority counts. Order by model, tool, left and right versions, method, priority (value, random, uncertainty, low margin, reverse). Positive checks left.",
    }, policy(
        io.load(src.DEST, PINS[7822]), io.load(src.file(7825, "policy"), PINS[7825])
    )


if __name__ == "__main__":
    io.save(DEST, *report())
