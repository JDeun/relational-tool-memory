"""R8562. Enumerate source choices and bound repairs of nonconstant tables."""

import numpy as np


def _votes(table):
    """Ignore equal days and abstain whenever neither candidate was returned."""
    first = second = 0
    for a in range(8):
        for b in range(8):
            if a == b:
                continue
            day = table[a, b]
            if day == a:
                first += 1
            elif day == b:
                second += 1
    return int(second > first), first == 56 or second == 56


def audit(tables, decisions, candidates, permutation):
    """Count individual hits and policy-pair wins, keeping every fixed error."""
    tables, decisions, candidates, permutation = map(
        np.asarray, (tables, decisions, candidates, permutation)
    )
    if (
        tables.shape != (256, 8, 8)
        or tables.dtype != np.uint8
        or (tables > 7).any()
        or decisions.shape != (256,)
        or decisions.dtype != np.uint8
        or (decisions > 1).any()
    ):
        raise ValueError("Expected day tables and binary direct source indices")
    if (
        candidates.ndim != 2
        or candidates.shape[1] != 2
        or len(candidates) == 0
        or candidates.dtype != np.int64
        or (candidates < 0).any()
        or (candidates > 7).any()
        or (candidates[:, 0] == candidates[:, 1]).any()
    ):
        raise ValueError("Expected two distinct candidate days for each order")
    if (
        permutation.shape != (256,)
        or permutation.dtype != np.int64
        or not np.array_equal(np.sort(permutation), np.arange(256))
    ):
        raise ValueError("Expected a permutation of all 256 notices")

    displayed = np.argsort(permutation)
    hits = np.zeros((2, 5), dtype=np.int64)
    fixed_count = fixed_wrong = 0
    first, second = candidates.T
    for family in range(32):
        for language in (0, 1):
            start = family * 8 + language * 4
            for destination in (0, 1):
                both = np.ones((len(candidates), 5), dtype=bool)
                for policy in (0, 1):
                    i = displayed[start + 2 * policy + destination]
                    correct = policy ^ destination
                    vote, fixed = _votes(tables[i])
                    fixed_count += int(fixed)
                    fixed_wrong += int(fixed and vote != correct)
                    read = tables[i, first, second]
                    direct = decisions[i]
                    # Only the ceiling uses the correct column for free choices.
                    answers = (
                        read,
                        candidates[:, vote],
                        read if fixed else candidates[:, direct],
                        candidates[:, direct],
                        read if fixed else candidates[:, correct],
                    )
                    for method, answer in enumerate(answers):
                        right = answer == candidates[:, correct]
                        hits[0, method] += np.count_nonzero(right)
                        both[:, method] &= right
                hits[1] += both.sum(axis=0)

    if hits[0, 4] != len(candidates) * (256 - fixed_wrong):
        raise AssertionError("Every fixed source error must survive the repair")
    if (hits[:, :3] > hits[:, 4:5]).any():
        raise AssertionError("A fixed-preserving method exceeded the ceiling")
    return {
        "hits": hits,
        "fixedWrong": np.asarray(fixed_wrong, dtype=np.int64),
        "fixedCount": np.asarray(fixed_count, dtype=np.int64),
    }
