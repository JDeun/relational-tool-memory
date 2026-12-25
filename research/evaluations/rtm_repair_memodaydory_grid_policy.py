"""Enumerate every four-bit truth table without reading any trial files."""

import json
from itertools import combinations
from math import comb

import numpy as np


def bits(n):
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.int64)


def evidence(y, columns):
    # Probability of this ordered table under every subset of input bits.
    prob = np.ones((len(y), 16))
    for m in range(16):
        for key in np.unique(columns & m):
            rows = columns & m == key
            n = int(rows.sum())
            s = y[:, rows].sum(axis=1)
            law = np.array([1 / ((n + 1) * comb(n, j)) for j in range(n + 1)])
            prob[:, m] *= law[s]
    return prob


def weights(y):
    x = bits(4)
    i, j = np.triu_indices(4, 1)
    design = np.column_stack((np.ones(16, dtype=int), x, x[:, i] * x[:, j]))
    mass = evidence(y, np.arange(16)).mean(axis=1)

    def distribution(n):
        tables = (bits(n) @ design[:, :n].T) % 2
        code = tables @ (1 << np.arange(16))
        if len(np.unique(code)) != 2**n:
            raise ArithmeticError("Dependent functions")
        return np.bincount(code, minlength=len(y)) / 2**n

    w = np.column_stack(
        (mass, distribution(5), distribution(11), np.full(len(y), 1 / len(y)))
    )
    np.testing.assert_allclose(w.sum(axis=0), 1, rtol=0, atol=1e-11)
    return w


def forecast(initial, columns, choice, measure):
    observed = evidence(initial, columns)
    likelihood = observed.mean(axis=1)
    assert np.allclose(likelihood, measure, rtol=1e-12, atol=1e-14)
    mass = observed / observed.sum(axis=1, keepdims=True)
    variance = np.zeros(len(initial))
    for k in range(2):
        mean = np.empty_like(mass)
        for m in range(16):
            keep = (columns & m) == ((2 * choice + k) & m)
            mean[:, m] = (2 * initial[:, keep].sum(axis=1) - keep.sum()) / (
                2 + keep.sum()
            )
        mu = (mean * mass).sum(axis=1, keepdims=True)
        variance += (mass * (mean - mu) ** 2).sum(axis=1)
    return variance


def split(y, w, pair):
    target = y[:, [0, 1, 14, 15]]
    initial = bits(8)
    columns = np.array(
        [2 * x + k for x in range(1, 7) if x not in pair for k in (0, 1)]
    )
    group = y[:, columns] @ (1 << np.arange(8))
    prior = w[:, 0]

    def predict(index, n):
        total = np.bincount(index, prior, minlength=n)
        joint = np.stack(
            [np.bincount(index, prior * col, minlength=n) for col in target.T], axis=1
        )
        return total, joint / total[:, None]

    p0, before = predict(group, 256)
    variance = []
    value = []
    metrics = []
    for choice in pair:
        variance.append(forecast(initial, columns, choice, p0))
        j = group * 4 + y[:, 2 * choice] * 2 + y[:, 2 * choice + 1]
        mass, after = predict(j, 1024)
        q = mass.reshape(256, 4) / p0[:, None]
        conditional = after.reshape(256, 4, 4)
        np.testing.assert_allclose(
            (q[:, :, None] * conditional).sum(axis=1), before, atol=1e-13
        )
        delta = np.mean((conditional - before[:, None, :]) ** 2, axis=2)
        gain = (q * delta).sum(axis=1)
        old = (before * (1 - before)).mean(axis=1)
        new = (q * (conditional * (1 - conditional)).mean(axis=2)).sum(axis=1)
        np.testing.assert_allclose(gain, old - new, atol=1e-13)
        value.append(gain)
        predicted = after[j]
        # Probabilities from sums over a discrete law. Resolve numerical ties.
        ties = np.abs(predicted - 0.5) < 1e-12
        success = (predicted > 0.5) & ~ties
        metrics.append(
            np.column_stack(
                (
                    ((predicted - target) ** 2).mean(axis=1),
                    (success == target).mean(axis=1),
                )
            )
        )

    def preference(a):
        diff = a[0] - a[1]
        return np.where(np.abs(diff) < 1e-12, 0.5, (diff > 0).astype(float))

    policy = np.stack((preference(variance), np.full(256, 0.5), preference(value)))
    scores = []
    for probability in policy:
        select = probability[group, None]
        scores.append(w.T @ (metrics[0] * select + metrics[1] * (1 - select)))
    return (
        np.stack(scores),
        int((policy[0] != policy[2]).sum()),
        int((policy[2] == 0.5).sum()),
    )


def experiment():
    y = bits(16)
    w = weights(y)
    parts = [split(y, w, pair) for pair in combinations(range(1, 7), 2)]
    means = np.mean([r[0] for r in parts], axis=0)
    np.testing.assert_allclose(means[:, 3, 1], 0.5, atol=1e-12, rtol=0)
    gaps = means[:2, :, 0].min(axis=0) - means[2, :, 0]
    laws = ("matched", "affine", "quadratic", "iid")
    methods = ("variance", "uniform", "value")
    return {
        "designs": len(parts),
        "policiesDiffer": sum(r[1] for r in parts),
        "valueTies": sum(r[2] for r in parts),
        "historyCount": len(parts) * 256,
        "metrics": {
            law: {
                method: {
                    "brier": float(means[i, j, 0]),
                    "accuracy": float(means[i, j, 1]),
                }
                for i, method in enumerate(methods)
            }
            for j, law in enumerate(laws)
        },
        "gaps": dict(zip(laws, gaps.tolist(), strict=True)),
        "mathPass": bool(gaps[0] > 1e-12),
        "keepForTrial": bool((gaps[:3] > 1e-12).all()),
    }


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2, sort_keys=True, allow_nan=False))
