"""Integer relation candidates. An expression keeps its identity across observations."""

import math
from ast import literal_eval
from functools import lru_cache
from itertools import permutations

import numpy as np
import rtm_repair_memoeditmap_feature as old


def ops(a, b):
    return (
        a + b,
        a - b,
        a * b,
        abs(a - b),
        a // b if b else None,
        -(-a // b) if b else None,
        a % b if b else None,
        min(a, b),
        max(a, b),
    )


@lru_cache(maxsize=1024)
def matches(x, y):
    # Candidate identities include operand positions, even if values coincide.
    n = len(x)
    if not (2 <= n <= 6) or not all(type(t) is int for t in (*x, y)):
        raise ValueError("Expected a small integer tuple and integer result")
    s = sum(x)
    agg = (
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
    )
    simple = frozenset(i for i, t in enumerate(agg) if t == y)
    pairs = set()
    composed = set()
    for i, j in permutations(range(n), 2):
        for a, value in enumerate(ops(x[i], x[j])):
            if value == y:
                pairs.add((i, j, a))
            if value is None:
                continue
            for k in range(n):
                if k == i or k == j:
                    continue
                for b, t in enumerate(ops(value, x[k])):
                    if t == y:
                        composed.add((i, j, k, a, b))
    return simple, frozenset(pairs), frozenset(composed)


def observe(x, y):
    return old.signature(x, y), matches(literal_eval(x), literal_eval(y))


def evidence(history, choices):
    if not history or len(choices) != 2:
        raise ValueError("Missing records or alternatives")
    ids = [o[1] for o in history]
    allowed = [frozenset.intersection(*g) for g in zip(*ids, strict=True)]
    episodic = np.mean(
        [old.difference(obs[0], [c[0] for c in choices]) for obs in history], axis=0
    )
    counts = np.asarray(
        [[len(group & c[1][i]) for c in choices] for i, group in enumerate(allowed)]
    )
    a, b = counts.T
    derived = np.stack(
        (
            (a - b) / np.maximum(1, a + b),
            np.log1p(a) - np.log1p(b),
            np.sign(a) - np.sign(b),
        ),
        1,
    )
    return np.r_[episodic, derived.ravel()], counts


def materialize(history, query, swap):
    x, a, b = query
    if swap:
        a, b = b, a
    if a == b:
        raise ValueError("Indistinct answer choices")
    features, support = evidence(
        [observe(*row) for row in history], [observe(x, s) for s in (a, b)]
    )
    examples = "".join(f"{u} -> {y}\n" for u, y in history)
    prompt = f"A tool applied the same calculation to each tuple.\n{examples}{x} -> ?\nA: {a}\nB: {b}\nAnswer:"
    return prompt, features, support


def pack(rows):
    text, key, support = map(np.asarray, zip(*rows, strict=True))
    np.testing.assert_allclose(key[::2], -key[1::2], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(support[::2], support[1::2, :, ::-1])
    return text, key, support


def train(runs):
    rows = []
    targets = []
    indices = []
    for i, pair in enumerate(runs):
        before, after = ([literal_eval(x) for x in t] for t in pair)
        if len(before[0]) != len(after[0]) or not all(
            type(x) is int for x in (*before[0], *after[0], *before[1:], *after[1:])
        ):
            continue
        indices.append(i)
        for rev, v, swap in np.ndindex(2, 2, 2):
            sample = pair[rev]
            rows.append(materialize([(sample[0], sample[1 + v])], pair[1 - rev], swap))
            targets.append(v ^ swap)
    text, keys, support = pack(rows)
    if keys.shape != (480, 19):
        raise ValueError("Unexpected training population")
    return {
        "trainText": text,
        "trainKey": keys,
        "trainTarget": np.array(targets),
        "trainSupport": support,
        "trainingTools": np.array(indices),
    }


def histories(pair, v):
    def pick(k, b):
        return (pair[k, 0], pair[k, 1 + b])

    h = pick(0, v)
    p = pick(1, v)
    return ((h,), (p,), (h, p), (pick(0, 1 - v), p))


def test(runs):
    shape = (64, 2, 4, 2)
    rows = []
    repaired = []
    for i, v in np.ndindex(64, 2):
        pair = runs[i]
        entries = histories(pair, v)
        for group in entries:
            for swap in range(2):
                rows.append(materialize(group, pair[2], swap))
        # Recompute from the corrected evidence, not from the clean state.
        new = list(entries[3])
        new[0] = (pair[0, 0], pair[0, 1 + v])
        repaired.extend(materialize(new, pair[2], swap) for swap in range(2))
    text, keys, support = pack(rows)
    clean = pack(repaired)
    items = [arr.reshape(*shape, *arr.shape[1:]) for arr in (text, keys, support)]
    for x, c in zip(items, clean, strict=True):
        np.testing.assert_array_equal(c, x[:, :, 2].reshape(c.shape))
    return {
        "testText": items[0],
        "testKey": items[1],
        "support": items[2],
        "repairedKey": clean[1],
        "repairedText": clean[0],
    }
