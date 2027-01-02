"""One-query Bayes decisions for the joint exact-match string objective.

Rows contain local program predictions only. The final two strings are the
predicted target pair. No environmental calls are made by this module.
"""

from math import fsum, isfinite


def _prepare(rows, weights):
    if len(rows) == 0 or len(rows) != len(weights):
        raise ValueError("Expected a nonempty weighted candidate set")
    width = len(rows[0])
    if width < 2 or any(len(row) != width for row in rows):
        raise ValueError("Need two target strings and a common number of probes")
    # Preserve candidate order inside each equivalence class for MAP ties.
    classes = {}
    for row, weight in zip(rows, weights, strict=True):
        if not isfinite(weight) or weight < 0:
            raise ValueError("Weights must be finite and nonnegative")
        if weight:
            classes.setdefault(tuple(row), []).append(weight)
    if not classes:
        raise ValueError("The total mass must be positive")
    return width - 2, [(row, fsum(group)) for row, group in classes.items()]


def _masses(candidates, index=None, reply=None):
    groups = {}
    for row, weight in candidates:
        if index is None or row[index] == reply:
            groups.setdefault(row[-2:], []).append(weight)
    return {pair: fsum(group) for pair, group in groups.items()}


def values(rows, weights):
    """Return prior MAP success and expected posterior MAP success per probe."""
    count, candidates = _prepare(rows, weights)
    total = fsum(weight for _, weight in candidates)
    prior = max(_masses(candidates).values()) / total
    result = []
    for i in range(count):
        groups = {}
        for row, weight in candidates:
            pairs = groups.setdefault(row[i], {})
            pairs.setdefault(row[-2:], []).append(weight)
        # Maximize the pair mass inside each reply, then sum over replies.
        score = fsum(max(fsum(w) for w in pairs.values()) for pairs in groups.values())
        result.append(score / total)
    return prior, result


def choose(rows, weights):
    """Select one mandatory query. Prefer earlier positions on numerical ties."""
    _, scores = values(rows, weights)
    if not scores:
        raise ValueError("No eligible probes")
    best = max(scores)
    return next(i for i, score in enumerate(scores) if best - score <= 1e-12)


def predict(rows, weights, index=None, reply=None):
    """Predict a pair before a probe or after conditioning on one observed reply."""
    count, candidates = _prepare(rows, weights)
    if index is not None and not 0 <= index < count:
        raise ValueError("Index must identify a probe, not a target")
    masses = _masses(candidates, index, reply)
    return max(masses, key=masses.get, default=None)
