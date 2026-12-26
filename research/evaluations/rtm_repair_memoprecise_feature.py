"""Numeric evidence preserving positions and cross-record transformations."""

from ast import literal_eval
from functools import lru_cache
from itertools import combinations, permutations, product

import numpy as np
from rtm_repair_memopick_data import row as original


@lru_cache(maxsize=4096)
def predictions(x, y, q):
    if not 2 <= len(x) == len(q) <= 5 or min(*x, *q) <= 0:
        raise ValueError("Expected positive coordinates")
    delta = [v - u for u, v in zip(x, q, strict=True)]
    ratio = [v / u for u, v in zip(x, q, strict=True)]
    pair = list(combinations(range(len(q)), 2))
    directions = (-1, 1)
    values = (
        [y],
        [y + c * d for d in delta for c in directions],
        [y * r for r in ratio],
        [
            y + a * delta[i] + b * delta[j]
            for i, j in pair
            for a, b in product(directions, repeat=2)
        ],
        [y * ratio[i] * ratio[j] for i, j in pair],
        [y * ratio[i] / ratio[j] for i, j in permutations(range(len(q)), 2)],
    )
    return tuple(np.asarray(z, dtype=float) for z in values)


def positions(x, y, q, a, b):
    if a == b:
        raise ValueError("Identical alternatives")
    s = 1 if a > b else -1

    def g(z):
        return np.arcsinh(z) / 8

    def pad(z):
        return s * g((*z, *([0] * (5 - len(z)))))

    return np.r_[s, s * g(y), s * (g(a) + g(b)) / 2, g(a) - g(b), pad(x), pad(q)]


def compare(cost):
    low = cost.min(1)
    smooth = np.exp(-16 * cost).mean(1)
    return [
        low[1] - low[0],
        np.exp(-16 * low[0]) - np.exp(-16 * low[1]),
        np.exp(-256 * low[0]) - np.exp(-256 * low[1]),
        smooth[0] - smooth[1],
    ]


@lru_cache(maxsize=8192)
def numeric(first, second, q, a, b):
    x, y = first
    w, z = second
    old = positions(x, y, q, a, b)
    new = positions(w, z, q, a, b)
    cols = [list(old), list(new), list((old + new) / 2)]
    options = np.array([a, b], dtype=float)[:, None]

    def errors(values):
        return abs(values - options) / (1 + abs(values) + abs(options))

    for h, k in zip(predictions(x, y, q), predictions(w, z, q), strict=True):
        u, v = errors(h), errors(k)
        for column, cost in zip(cols, (u, v, (u + v) / 2), strict=True):
            column.extend(compare(cost))
    return np.array(cols)


def expand(records, question, order):
    pair = [(literal_eval(x), int(v)) for x, v in records]
    q, a, b = question
    return numeric(*pair, literal_eval(q), int(a), int(b)) * (1 - 2 * order)


def row(records, question, order):
    text, key, support = original(records, question, order)
    return text, np.concatenate([key, expand(records, question, order)], -1), support


def expand_panel(runs, base):
    entries = []
    for i, k, h, b, j in np.ndindex(64, 2, 2, 2, 2):
        old, new, q = runs[i, [k, 1 - k, 2]]
        added = expand(((old[0], old[h + 1]), (new[0], new[b + 1])), q, j)
        entries.append(added)
    return np.concatenate([base.reshape(1024, 3, 19), np.stack(entries)], -1)
