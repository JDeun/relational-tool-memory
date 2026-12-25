"""Exhaustive affine treatment effects on quadratic and unrestricted truth tables."""

import json
from itertools import combinations

import numpy as np
from rtm_repair_memodaydory_grid_policy import bits


def functions():
    x = bits(4)
    i, j = np.triu_indices(4, 1)
    d = np.column_stack((np.ones(16, dtype=int), x, x[:, i] * x[:, j]))
    return ((bits(11) @ d.T) % 2).reshape(2048, 8, 2)


def match(x, seen, effects):
    patterns = np.column_stack((np.ones(8, dtype=int), bits(3)))
    affine = (bits(4) @ patterns.T) % 2
    indices = affine[:, seen] @ (1 << np.arange(5))
    if len(np.unique(indices)) != 16:
        raise ArithmeticError("Insufficient span")
    lookup = np.full(32, -1)
    lookup[indices] = affine[:, x]
    return lookup[effects @ (1 << np.arange(5))]


def evaluate(y, restricted):
    changes = y[:, :, 0] ^ y[:, :, 1]
    total = used = correct = ambiguous = groups = 0
    for seen in combinations(range(8), 5):
        ix = y[:, seen, :].reshape(len(y), 10) @ (1 << np.arange(10))
        sizes = np.bincount(ix, minlength=1024)
        contexts = sorted(set(range(8)) - set(seen))
        for x in contexts:
            effect = match(x, seen, changes[:, seen])
            keep = effect >= 0
            if restricted:
                if not keep.all() or not np.array_equal(effect, changes[:, x]):
                    raise ArithmeticError("Effect mismatch")
                count = np.bincount(ix, changes[:, x], minlength=1024)
                if not np.all((count == sizes) | (count == 0)):
                    raise ArithmeticError("Ambiguous effect")
            for k in (0, 1):
                total += len(y)
                used += int(keep.sum())
                prediction = y[:, x, k] ^ effect
                correct += int(((prediction == y[:, x, 1 - k]) & keep).sum())
                ones = np.bincount(ix, y[:, x, 1 - k], minlength=1024)
                ambiguous += int(((sizes > 0) & (2 * ones == sizes)).sum())
                groups += int((sizes > 0).sum())
    if (
        ambiguous != groups
        or (restricted and correct != used)
        or (not restricted and (2 * correct != used or 2 * used != total))
    ):
        raise ArithmeticError("Incorrect conditional probabilities")
    return {
        "tables": len(y),
        "directedChecks": total,
        "nonAbstentions": used,
        "correct": correct,
        "accuracy": correct / used,
        "conditioningGroups": groups,
        "equalIndividualCounts": ambiguous,
    }


if __name__ == "__main__":
    result = {
        "quadratic": evaluate(functions(), True),
        "uniform": evaluate(bits(16).reshape(-1, 8, 2), False),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
