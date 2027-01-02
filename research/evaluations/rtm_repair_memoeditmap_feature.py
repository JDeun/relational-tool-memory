"""R7771. Explicit input-to-output relations for one observed candidate at a time."""

import ast
import math
import re
from collections import Counter
from fractions import Fraction
from itertools import combinations

import numpy as np

WORDS = re.compile(r"[a-z]+|[0-9]+")
QUANTITIES = re.compile(r"(?<!\d)[+-]\d+(?:\.\d+)?|\d+(?:\.\d+)?")


def render(value):
    if isinstance(value, dict):
        value = tuple(value.values())
    if isinstance(value, (tuple, list)):
        return " ".join(map(render, value))
    return str(value).lower()


def signature(x, y):
    before, after = (render(ast.literal_eval(s)) for s in (x, y))
    slots = [Counter() for _ in range(10)]
    fields = list(WORDS.finditer(before))
    tokens = [m.group() for m in fields]
    order = sorted(set(tokens))
    for j, word in enumerate(WORDS.findall(after)):
        where = [k for k, w in enumerate(tokens) if w == word]
        if not where:
            slots[5][(j, word)] += 1
            continue
        slots[1][(j, len(where))] += 1
        rank = order.index(word)
        slots[4][(j, rank, rank - len(order))] += 1
        for k in where:
            slots[0][(j, k, k - len(fields))] += 1
            item = fields[k]
            left = before[: item.start()][-1:]
            right = before[item.end() :][:1]
            for direction, marker in ((-1, left), (1, right)):
                if marker and not marker.isalnum() and not marker.isspace():
                    slots[2][(j, direction, marker)] += 1
                if 0 <= k + direction < len(tokens):
                    slots[3][(j, direction, tokens[k + direction])] += 1
    a, b = ([Fraction(n) for n in QUANTITIES.findall(text)] for text in (before, after))
    for j, v in enumerate(b):
        for i, u in enumerate(a):
            if v == u:
                slots[6][(j, i)] += 1
            if (v - u).denominator == 1:
                slots[7][(j, i, v - u)] += 1
            if u:
                slots[8][(j, i, v / u)] += 1
        for i, k in combinations(range(len(a)), 2):
            s, t = a[i], a[k]
            values = (
                s + t,
                s - t,
                t - s,
                s * t,
                s / t if t else None,
                t / s if s else None,
                min(s, t),
                max(s, t),
            )
            for op, value in enumerate(values):
                if value == v:
                    slots[9][(j, i, k, op)] += 1
    return tuple(slots)


def cosine(a, b):
    score = sum(value * b[key] for key, value in a.items())
    if not score:
        return 0.0
    return score / math.sqrt(
        sum(x * x for x in a.values()) * sum(y * y for y in b.values())
    )


def difference(slot, candidates):
    return np.array(
        [cosine(x, a) - cosine(x, b) for x, a, b in zip(slot, *candidates, strict=True)]
    )


def transform(runs):
    if runs.shape != (64, 2, 2, 3):
        raise ValueError("Need observed and new inputs for two tools")
    out = []
    for pair in runs.reshape(-1, 2, 3):
        (past, aa, ab), (current, ca, cb) = pair
        options = [signature(current, c) for c in (ca, cb)]
        for old in (aa, ab):
            out.append(difference(signature(past, old), options))
    return np.array(out).reshape(64, 2, 2, 10)


def fit(training):
    if training.shape != (4, 64, 2, 2, 10) or not np.isfinite(training).all():
        raise ValueError("Expected four old panels")
    x = training.reshape(-1, 10)
    target = np.tile([1.0, -1.0], 512)
    return np.linalg.solve(x.T @ x + np.eye(10), x.T @ target)
