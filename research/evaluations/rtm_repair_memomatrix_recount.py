"""R8382. Independent matched-world, question and score checks in NumPy."""

from itertools import product

import numpy as np


def _verify(stored, expected, atol=0):
    for key, result in expected.items():
        actual = np.asarray(stored[key])
        if actual.shape != np.shape(result):
            raise AssertionError(f"Unexpected {key} shape {actual.shape}")
        if atol:
            np.testing.assert_allclose(
                actual, result, rtol=0, atol=atol, equal_nan=False, err_msg=key
            )
        else:
            np.testing.assert_array_equal(actual, result, err_msg=key)


def _worlds(public, score):
    """Generate the matched outcomes by direct indexing, without SQL."""
    n = len(public["a"])
    rng = np.random.default_rng(837702)
    catalog = rng.integers(4, size=(n, 4, 8))
    previous = rng.integers(4, size=n)
    exception = rng.integers(4, size=(n, 8)) == 0
    archive = catalog[np.arange(n), previous].copy()
    archive += exception * rng.integers(1, 4, size=(n, 8))
    archive %= 4
    _verify(public, {"a": catalog, "h": archive})
    switched = (previous + rng.integers(1, 4, size=n)) % 4
    current = np.stack((previous, switched), axis=1).repeat(2, axis=1)
    days = catalog[np.arange(n)[:, None], current].copy()
    keep = np.zeros_like(days)
    for fork in (1, 3):
        keep[:, fork] = 1
        days[:, fork][exception] = archive[exception]
    flags = exception[:, 2:]
    _verify(
        score,
        {
            "b": previous,
            "d": current,
            "retain": keep,
            "y": days,
            "exception": flags,
            "exceptionCount": np.array([(~flags).sum(), flags.sum()]),
        },
    )
    return days, flags


def _question(a, h, policy):
    """Count independent probe/target retention coins for every provider pair."""
    n = len(a)
    rows = np.arange(n)[:, None]
    items = np.arange(6)
    joint = np.zeros((n, 2, 4, 6, 4), dtype=np.int64)
    for old, new in product(range(4), repeat=2):
        different = a[:, old] != h
        # In units of 1/12, an individual match has weight 9, a mismatch 1.
        weight = np.prod(np.where(different, 1, 9), axis=1) * (3 if old == new else 1)
        fresh = a[:, new]
        held = np.where(different, h, fresh)
        for probe, receipt, target in product(range(2), (fresh, held), (fresh, held)):
            joint[rows, probe, receipt[:, probe, None], items, target[:, 2:]] += weight[
                :, None
            ]
    total = joint.sum(axis=(2, 4))
    np.testing.assert_array_equal(total, np.broadcast_to(total[:, :1, :1], total.shape))
    best = joint.max(axis=-1).sum(axis=(2, 3))
    chosen = best.argmax(axis=1)
    _verify(policy, {"probe": chosen})
    receipt_mass = joint.sum(axis=-1)[:, :, :, 0] / total[:, :, :1]
    _verify(policy, {"mass": receipt_mass}, atol=1e-12)
    # Branches with no support fall back to the prior.
    prior = joint.sum(axis=2)
    data = np.concatenate((prior[:, :, None], joint), axis=2)
    possible = data.sum(axis=-1, keepdims=True) > 0
    data = np.where(possible, data, prior[:, :, None])
    prob = data / data.sum(axis=-1, keepdims=True)
    for model in range(2):
        actual = policy["p"][model, ..., 9, :]
        np.testing.assert_allclose(actual, prob, atol=1.3e-7, rtol=0)
        np.testing.assert_array_equal(actual.argmax(axis=-1), data.argmax(axis=-1))
    return chosen


def _intervals(hits):
    """A row of multiplicities resamples whole histories for all methods."""
    n = hits.shape[2]
    draws = np.random.default_rng(837704).integers(n, size=(4096, n))
    weights = np.ones((4097, n), dtype=np.float64)
    for i, row in enumerate(draws, start=1):
        weights[i] = np.bincount(row, minlength=n)
    del draws
    differences = np.empty((2, 4097, 6))
    for j in range(2):
        tally = weights @ hits[j, 0].sum(axis=1)
        before = weights @ hits[j, 2, :, :, 0].sum(axis=1)
        rival = tally[:, (1, 2, 7, 8, 9)].max(axis=1)
        controls = np.column_stack((tally[:, 3:7], before, rival))
        differences[j] = (tally[:, :1] - controls) / (24 * n)
    delta = differences[:, 0]
    interval = np.percentile(differences[:, 1:], (2.5, 97.5), axis=1).transpose(1, 2, 0)
    return delta, interval


def recount(public, policy, score):
    """Audit all R8381 outcomes, paired summaries and statistical gates."""
    days, flags = _worlds(public, score)
    n = len(days)
    p = policy["p"]
    if p.shape != (2, n, 2, 5, 6, 11, 4) or not np.isfinite(p).all() or (p < 0).any():
        raise AssertionError("Invalid forecast table")
    np.testing.assert_allclose(p.sum(-1, dtype=float), 1, atol=2e-7, rtol=0)
    question = _question(public["a"], public["h"], policy)
    _verify(score, {"probe": question})
    hits = np.zeros((2, 3, n, 4, 11), dtype=np.int64)
    squared = np.zeros_like(hits, dtype=float)
    split = np.zeros((2, 3, 4, 2, 11))
    copies = np.zeros_like(split)
    if score["decision"].shape != (2, 3, n, 4, 6, 11):
        raise AssertionError("Invalid decision table")
    prior = public["h"][:, 2:]
    rows = np.arange(n)
    for j, fork in product(range(2), range(4)):
        target = days[:, fork, 2:]
        probe_answers = days[rows, fork, question]
        branches = (
            (question, probe_answers + 1),
            (0, days[:, fork, 0] + 1),
            (0, 0),
        )
        for stage, (probe, branch) in enumerate(branches):
            forecasts = p[j, rows, probe, branch].astype(float)
            prediction = np.argmax(forecasts, axis=3)
            np.testing.assert_array_equal(
                prediction, score["decision"][j, stage, :, fork]
            )
            correct = prediction == target[:, :, None]
            copied = prediction == prior[:, :, None]
            hits[j, stage, :, fork] = correct.sum(axis=1)
            # Multiclass Brier score via the probability of the observed class.
            observed = np.take_along_axis(forecasts, target[..., None, None], axis=3)
            brier = 1 - 2 * observed[..., 0] + (forecasts**2).sum(axis=3)
            squared[j, stage, :, fork] = brier.mean(axis=1)
            for flag, mask in enumerate((~flags, flags)):
                if mask.any():
                    split[j, stage, fork, flag] = correct[mask].mean(axis=0)
                    copies[j, stage, fork, flag] = copied[mask].mean(axis=0)
    forks = hits.sum(axis=2)
    counts = forks.sum(axis=2)
    brier = squared.mean(axis=(2, 3))
    delta, interval = _intervals(hits)
    threshold = (delta >= 0.02) & (interval[:, :, 0] > 0)
    bound = policy["ceiling"]
    ceiling = np.tile([bound[1, 1], bound[0, 1], bound[0, 0]], (2, 1))
    _verify(
        score,
        {
            "accuracy": counts / (24 * n),
            "byGroup": hits / 6,
            "byFork": forks / (6 * n),
            "byGroupBrier": squared,
            "byForkBrier": squared.mean(axis=2),
            "brier": brier,
            "copy": copies,
            "byException": split,
            "delta": delta,
            "interval": interval,
            "ceiling": ceiling,
        },
        atol=1e-12,
    )
    _verify(
        score,
        {
            "improved": threshold[:, :5].all(axis=1),
            "internal": threshold.all(axis=1),
        },
    )
    return {
        "counts": counts,
        "forkCounts": forks,
        "probeCounts": np.bincount(question, minlength=2),
        "brier": brier,
        "delta": delta,
        "interval": interval,
    }
