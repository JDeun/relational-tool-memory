"""Check competing record explanations jointly, then count fixed recheck votes."""

from ast import literal_eval
from itertools import permutations
from math import prod

import numpy as np
from rtm_repair_memocalc_feature import ops
from rtm_repair_memofixedmix_verify import _events


def _simple(x):
    n = len(x)
    total = sum(x)
    return (
        *x,
        total,
        prod(x),
        min(x),
        max(x),
        max(x) - min(x),
        total // n,
        -(-total // n),
        n,
        len(set(x)),
        sum(v != 0 for v in x),
    )


def _ranks(records):
    # Run each expression on both inputs in lockstep. A single pair of
    # operand indices and operations must produce both requested outputs.
    x, y = (literal_eval(str(s)) for s in records[:, 0])
    if (
        not isinstance(x, tuple)
        or not isinstance(y, tuple)
        or not 2 <= len(x) == len(y) <= 6
        or any(type(v) is not int for v in (*x, *y))
    ):
        raise ValueError("Expected equal-size integer inputs")
    values = records[:, 1:].astype(np.int64)
    rank = {(a, b): 3 for a in values[0] for b in values[1]}
    for pair in zip(_simple(x), _simple(y), strict=True):
        if pair in rank:
            rank[pair] = 0
    for i, j in permutations(range(len(x)), 2):
        for u, v in zip(ops(x[i], x[j]), ops(y[i], y[j]), strict=True):
            if u is None or v is None:
                continue
            if (u, v) in rank:
                rank[u, v] = min(1, rank[u, v])
            for k in range(len(x)):
                if k in (i, j):
                    continue
                for pair in zip(ops(u, x[k]), ops(v, y[k]), strict=True):
                    if pair in rank:
                        rank[pair] = min(2, rank[pair])
    return np.array([[rank[a, b] for b in values[1]] for a in values[0]])


def verify(runs, witness):
    """Verify signs of original vs flipped complexity without accessing queries."""
    runs, w = np.asarray(runs), np.asarray(witness)
    if runs.shape != (64, 3, 3) or w.shape != (64, 2, 2, 2, 2):
        raise ValueError("Invalid run or witness shape")
    if w.dtype.kind != "i" or not np.isin(w, (-1, 0, 1)).all():
        raise ValueError("Witness must contain signed integer decisions")
    np.testing.assert_array_equal(w[:, 0], w[:, 1].swapaxes(1, 2)[..., ::-1])
    for slot in range(2):
        np.testing.assert_array_equal(w[..., slot], -np.flip(w[..., slot], 2 + slot))
        for order in range(2):
            values = runs[:, order ^ slot, 1:].astype(np.int64)
            same = w[values[:, 0] == values[:, 1], order]
            np.testing.assert_array_equal(same[..., slot], 0)
            np.testing.assert_array_equal(same, np.flip(same, 1 + slot))
    rank = np.stack([_ranks(pair) for pair in runs[:, :2]])
    for slot in range(2):
        expected = np.sign(rank - np.flip(rank, 1 + slot))
        np.testing.assert_array_equal(w[:, 0, ..., slot], expected)
    return w


def score(base, flip):
    """Integrate the seven unchanged or rechecked cases over the R7998 law."""
    base, flip = np.asarray(base), np.asarray(flip)
    if (
        base.shape[:-1] != (2, 3, 64, 2, 2, 2)
        or not base.shape[-1]
        or flip.shape != (*base.shape[:-1], 2, 3, base.shape[-1])
    ):
        raise ValueError("Invalid vote layout")
    for a in (base, flip):
        if a.dtype.kind not in "iuf" or not np.isin(a, (-1, 0, 1)).all():
            raise ValueError("Invalid signed vote")
    k = base.shape[-1]
    votes = np.concatenate(
        (base[..., None, :], flip.reshape(*base.shape[:-1], 6, k)), axis=-2
    ).reshape(2, 3, 16, 8, 2, 2, 7, k)
    law = _events()

    def mean(weights, values):
        # Cast before reduction so disagreements sum across all eight rows.
        return (
            np.einsum(
                "phbcq,mpfrhbck->mfqk", weights, values.astype(float), optimize=True
            )
            / 8
        )

    groups = sum(
        mean(law[..., t, :], (votes == label) + 0.5 * (votes == 0))
        for t, label in enumerate((1, -1))
    )
    changed = mean(law.sum(-2), votes != votes[..., :1])
    if np.any(abs(groups - groups[..., :1]) > changed + 1e-12):
        raise ArithmeticError("Accuracy gap exceeds the disagreement rate")
    return {"groups": groups, "changed": changed, "summary": groups.mean((1, 2))}
