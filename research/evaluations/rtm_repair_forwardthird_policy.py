"""R7381. A different third intervention under matched two-observation laws."""

from fractions import Fraction as F

import numpy as np
import rtm_repair_forwardsource_policy as base
import rtm_repair_forwardsource_tools as tools

io, PINS, src = base.io, base.PINS, base.src
REG = "2df69d91a3e7500caec34ab1ed070fddfede833b"
SOURCES = (7369, 7378)
PAIRS = ((F(19, 20), F(13, 20), F(72, 91)), (F(13, 20), F(19, 20), F(0)))


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-forwardthird-{label}.json"


DEST = file(7381, "policy")


def two(h, q, c):
    # Probability of each past label pair and two responses, summed over the hidden rule.
    r = [3 * h / 4, 3 * (1 - h) / 4, F(1, 8), F(1, 8)]
    check = [q, 1 - q]

    def term(a, i, j):
        return r[a] * check[i] * (c * int(i == j) + (1 - c) * check[j]) / 2

    return [
        term(a, i, j) + term(a ^ 1, i ^ 1, j ^ 1) for a, i, j in np.ndindex(4, 2, 2)
    ]


def policy():
    laws = [two(*row) for row in PAIRS]
    if laws[0] != laws[1] or sum(laws[0]) != 1:
        raise ValueError("Paired laws differ")
    rates = [[2 * q * (1 - q) * (1 - c**k) for _, q, c in PAIRS] for k in (2, 1)]
    a, b = rates[0]
    choices = np.zeros((2, 5))
    for i, n in enumerate((3, 4)):
        for k in range(n + 1):
            x = a**k * (1 - a) ** (n - k)
            y = b**k * (1 - b) ** (n - k)
            choices[i, k] = 1 if y > x else 0.5 if y == x else 0
    return {
        "two": np.asarray(laws, float).reshape(2, 4, 2, 2),
        "rates": np.asarray(rates, float),
        "decision": choices,
    }


def inspect(d, x):
    probes = np.column_stack((d["probes"], x["second"]))
    pairs, extra = tools._plan(
        d["anchor"], d["historyExample"][:, 0], probes, d["ticket"][:, 0], seed=7381039
    )
    replies = np.asarray(
        [
            [tools.execute(s // 2, w, row) for w in range(2)]
            for s, row in enumerate(extra)
        ]
    )
    same = []
    for s, pair in enumerate(pairs):
        a = tools._programs(pair, x["second"][s], x["response"][s])
        b = tools._programs(pair, extra[s], replies[s])
        same.append(a[:, None] == b[None, :])
    return {"third": extra, "thirdResponse": replies, "same": np.stack(same)}


def inputs():
    return io.load(src.DEST, PINS[7369]), io.load(base.DEST, PINS[7378])


def report():
    return {
        "run": 7381,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Two-check observational law by environment, history, and response directions. Mismatch rates for independent and shared copy switches. Decisions use n=3 or 4 other operations and count of mismatches. Same compares inferred programs for actual second and third responses.",
    }, {**inspect(*inputs()), **policy()}


if __name__ == "__main__":
    io.save(DEST, *report())
