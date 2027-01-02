"""Relative positions for a *single* observed input and output, without an operator ID."""

import ast
import re
from collections import Counter

import numpy as np
from rtm_repair_apimemo_relation import features

BINS = 8
INDEX = 32
WIDTH = 1 + INDEX + 3 * BINS * BINS


def unit(v):
    size = np.linalg.norm(v)
    return v / size if size else v


def leaves(value):
    if isinstance(value, dict):
        value = tuple(value.items())
    if isinstance(value, (set, frozenset)):
        value = tuple(sorted(value, key=repr))
    if isinstance(value, (tuple, list)):
        for v in value:
            yield from leaves(v)
    else:
        yield value


def views(value):
    raw = tuple(leaves(value))
    text = [
        (t.decode("latin1") if isinstance(t, bytes) else str(t)).casefold() for t in raw
    ]
    symbols = tuple(c for t in text for c in t if c.isalnum())
    words = tuple(w for t in text for w in re.findall(r"[a-z]+|[0-9]+", t))
    atoms = tuple((type(t).__name__, t) for t in raw)
    return symbols, words, atoms


def alignment(a, b):
    grid = np.zeros((BINS, BINS))
    ca, cb = Counter(a), Counter(b)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if x == y:
                row = (2 * i + 1) * BINS // (2 * len(a))
                col = (2 * j + 1) * BINS // (2 * len(b))
                grid[row, col] += 1 / np.sqrt(ca[x] * cb[y])
    return unit(grid.flatten())


def marks(value, seq, others):
    # Compare a candidate offset to span boundaries in the input, at both
    # zero- and one-based origins. No call to the operator being predicted.
    n = len(seq)
    a = np.zeros(INDEX)
    if not n or not -1 <= value <= n + 1:
        return a
    u = min(1, max(0, value / max(1, n - 1)))
    a[:8] = [
        1 - u,
        u,
        value == 0,
        value == 1,
        value == n - 1,
        value == n,
        value < 0,
        value > n,
    ]
    for j, offset in enumerate((value, value - 1)):
        pos = 8 + 12 * j
        if 0 <= offset < n:
            same = [i for i, q in enumerate(seq) if q == seq[offset]]
            rank = same.index(offset) / max(1, len(same) - 1)
            a[pos : pos + 4] = [len(same) > 1, len(same) == 1, 1 - rank, rank]
        for t in others:
            if type(seq) in (str, bytes) and type(t) is type(seq):
                needle = t
            elif isinstance(seq, (list, tuple)):
                needle = (
                    type(seq)(t) if isinstance(t, (tuple, list)) else type(seq)([t])
                )
            else:
                continue
            width = len(needle)
            if not width:
                continue
            starts = [i for i in range(n - width + 1) if seq[i : i + width] == needle]
            for shift, delta in enumerate((0, width)):
                bounds = [i + delta for i in starts]
                if offset in bounds:
                    rank = bounds.index(offset) / max(1, len(bounds) - 1)
                    ix = pos + 4 + 4 * shift
                    a[ix : ix + 4] = np.maximum(
                        a[ix : ix + 4], [1, len(bounds) > 1, 2 * (1 - rank), 2 * rank]
                    )
    return unit(a)


def location(x, y):
    args, v = ast.literal_eval(x), ast.literal_eval(y)
    if not isinstance(args, tuple):
        raise TypeError("Expected tuple")
    out = np.zeros(WIDTH)
    if type(v) is int:
        for i, seq in enumerate(args):
            if isinstance(seq, (tuple, list, str, bytes)):
                out[1 : 1 + INDEX] = marks(v, seq, args[:i] + args[i + 1 :])
                break
    else:
        out[1 + INDEX :] = np.concatenate(
            [alignment(a, b) for a, b in zip(views(args), views(v), strict=True)]
        )
    if not out.any():
        out[0] = 1
    return unit(out)


def paired(x, y):
    base = features(x, y)
    return base, np.concatenate([np.sqrt(0.75) * base, 0.5 * location(x, y)])


def encode(runs):
    if runs.ndim != 3 or runs.shape[1:] != (3, 3):
        raise ValueError("Expected panels of three calls")
    items = [paired(x, y) for x, a, b in runs.reshape(-1, 3) for y in (a, b)]
    both = tuple(
        np.stack(v).reshape(len(runs), 3, 2, -1) for v in zip(*items, strict=True)
    )
    for t in both:
        np.testing.assert_allclose(np.linalg.norm(t, axis=-1), 1.0, atol=1e-12, rtol=0)
    return both
