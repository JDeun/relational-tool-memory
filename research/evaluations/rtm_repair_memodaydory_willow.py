"""WILLOW. Distill actions and four-class beliefs from a learned pair of ports."""

import json
import sys
from fractions import Fraction as F
from itertools import combinations
from math import fsum, lcm, log, prod
from pathlib import Path

import rtm_repair_memodaydory_fir as fir

PAIRS = tuple(combinations(range(7), 2))
GRID = tuple(F(i, 8) for i in range(9))


def index(word, pair):
    a, b = pair
    return 2 * (word[a] > 0) + (word[b] > 0)


def table(row, pair):
    cells = [0] * 4
    for word, count in zip(fir.KEYS, row, strict=True):
        cells[index(word, pair)] += count
    return cells


def mutual_information(cells):
    """Compute unsmoothed MI in nats in a single controlled condition."""
    n = sum(cells)
    a, b, c, d = cells
    first = (a + b, c + d)
    second = (a + c, b + d)
    return fsum(
        v / n * log(v * n / (first[i // 2] * second[i % 2]))
        for i, v in enumerate(cells)
        if v
    )


def select(freq):
    if len(freq) != 8 or any(len(r) != 128 or min(r) < 0 or not sum(r) for r in freq):
        raise ValueError("expected eight nonempty frequency tables")
    winners = []
    for start in (0, 4):
        scores = {
            pair: fsum(
                mutual_information(table(r, pair)) for r in freq[start : start + 4]
            )
            / 4
            for pair in PAIRS
        }
        winners.append(max(PAIRS, key=scores.get))
    return winners


def weights(freq, pairs):
    rows = []
    for i, row in enumerate(freq):
        pair = pairs[i // 4]
        joint = [1 + 2 * k for k in table(row, pair)]
        n = sum(row)
        margins = {}
        for j in range(7):
            if j not in pair:
                pos = fir.positive(row, j)
                margins[j] = (1 + 2 * (n - pos), 1 + 2 * pos)
        out = [
            joint[index(z, pair)] * prod(m[z[j] > 0] for j, m in margins.items())
            for z in fir.KEYS
        ]
        if sum(out) != (2 * n + 4) * (2 * n + 2) ** 5:
            raise ArithmeticError("pair normalization")
        rows.append(out)
    # Counts can change under source corrections. Keep the denominator common
    # even if the eight control strata no longer have equal sample sizes.
    den = lcm(*map(sum, rows))
    result = []
    for row in rows:
        scale = den // sum(row)
        result.append([v * scale for v in row])
    return result


def smooth(freq):
    return weights(freq, select(freq))


def policy(states, q):
    decisions, posterior, _, fixed, _, scores = fir.plan(states, q)
    targets = []
    for z in sorted(states):
        action = decisions[z][0]
        row = posterior[z]
        if min(row) <= 0 or (action and (z[2 + action] or z.count(0) <= 2)):
            raise ArithmeticError("invalid teacher target")
        targets.append([list(z), action, list(row)])
    return {
        "q": str(q),
        "targets": targets,
        "fixed": list(fixed),
        "scores": {k: v.metrics() for k, v in scores.items()},
    }


def fit(device):
    freq = device["freq"]
    pairs = select(freq)
    states = fir.marginalize(weights(freq, pairs))
    if len(states) != 264:
        raise ArithmeticError("incomplete history grid")
    return {
        "seed": device["seed"],
        "freq": freq,
        "port": device["port"],
        "rates": device["rates"],
        "pairs": [list(p) for p in pairs],
        "policies": [policy(states, q) for q in GRID],
    }


if __name__ == "__main__":
    devices = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps([fit(d) for d in devices], default=str, sort_keys=True))
