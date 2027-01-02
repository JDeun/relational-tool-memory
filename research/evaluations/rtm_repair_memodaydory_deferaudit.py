"""Independently audit the post-seal selective-answer counts and paired intervals."""

import numpy as np
from rtm_repair_memodaydory_modcheck import _targets

OTHERS = (0, 1, 2, 4, 5, 6)
DRAWS = 4096


def _validate(bank, index, pred, keep):
    n = len(bank["old"])
    if (
        not n
        or bank["old"].shape != (n, 32)
        or bank["truth"].shape != (n, 2, 32)
        or not np.isin(bank["old"], (-1, 1)).all()
        or not np.isin(bank["truth"], (-1, 1)).all()
        or bank["prob"].shape != (n, 3, 2, 4, 3, 32)
        or index.shape != (32,)
        or index.dtype.kind not in "iu"
        or not np.array_equal(np.sort(index), np.arange(32))
    ):
        raise ValueError("Invalid twin histories or site permutation")
    p = bank["prob"][..., 0, :]
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid change probability")
    if (
        pred.shape != (7, n, 3, 2, 4, 2, 32)
        or keep.shape != (5, *pred.shape)
        or pred.dtype != np.bool_
        or keep.dtype != np.bool_
        or not np.all(keep.sum(-1) == 24)
    ):
        raise ValueError("Expected 24 retained answers per 32-site deployment")
    for x in (p[..., None, :], pred, keep):
        np.testing.assert_array_equal(x[..., :2, :, :], x[..., 2:, :, :])
    # Reversing both source labels cannot change whether the selection is right.
    changed = bank["old"][:, None, :] != bank["truth"]
    return (p > 0.5) == changed[:, None, :, None, :]


def _outcomes(pred, keep, labels, invariant, korean, source):
    n = len(labels)
    groups = np.stack((~invariant, invariant, ~korean, korean), axis=1).astype(np.int16)
    np.testing.assert_array_equal(groups.sum(0), [16] * 4)
    totals = np.empty((5, 7, 3, 4))
    answered_source = np.empty_like(totals)
    deferred_source = np.empty_like(totals)
    coverage = np.empty((*totals.shape, 4))
    correct = np.empty_like(coverage)
    common = np.empty((7, 3, 4))
    own_stale = np.empty((5, 7, n, 3))
    shared_stale = np.empty((7, n, 3))
    denominator = 4 * n

    def partition(items):
        # Count selections per site first. Two partitions of the 32 sites
        # then give the type and language totals, with no subgroup reweighting.
        counts = items.sum((0, 2, 4))
        return (counts @ groups) / denominator

    def history(items):
        # Both twins and both orientations stay within their history.
        return items.sum((2, 4, 5)) / 4

    for arm in range(7):
        right = pred[arm] == labels[:, None, :, None]
        shared_hits = history(right & keep[4, 3])
        common[arm] = shared_hits.mean(0)
        shared_stale[arm] = shared_hits[..., 1]
        for rule in range(5):
            retained = keep[rule, arm]
            success = right & retained
            per_history = history(success)
            own_stale[rule, arm] = per_history[..., 1]
            totals[rule, arm] = per_history.mean(0)
            coverage[rule, arm] = partition(retained)
            correct[rule, arm] = partition(success)
            for mask, out in (
                (retained, answered_source),
                (~retained, deferred_source),
            ):
                # At each site both orientations have the same source correctness.
                out[rule, arm] = (mask.sum(4) * source).sum((0, 2, 4)) / denominator

    np.testing.assert_array_equal(common[3], totals[4, 3])
    for start in (0, 2):
        for counts, expected in ((coverage, 24), (correct, totals)):
            np.testing.assert_allclose(
                counts[..., start : start + 2].sum(-1), expected, rtol=0, atol=1e-12
            )
    rivals = np.concatenate(
        (own_stale[:4, 3], own_stale[4, list(OTHERS)], shared_stale[list(OTHERS)])
    )
    return {
        "hits": totals,
        "retainedSource": answered_source,
        "deferredSource": deferred_source,
        "coverage": coverage,
        "correct": correct,
        "common": common,
    }, own_stale[4, 3] - rivals


def _bounds(values):
    """Linear empirical quantiles at 1/40 and 39/40 along the resample axis."""
    ordered = np.sort(values, axis=0)
    out = []
    for multiplier in (1, 39):
        i, remainder = divmod(multiplier * (DRAWS - 1), 40)
        out.append(((40 - remainder) * ordered[i] + remainder * ordered[i + 1]) / 40)
    return np.stack(out, axis=-1)


def _bootstrap(gaps):
    n = gaps.shape[1]
    rng = np.random.default_rng(976407)
    # Frequency counts preserve exactly the same sampled histories for every
    # candidate and copy rate. Scale only after summing their contributions.
    frequency = np.empty((DRAWS, n))
    for row in frequency:
        row[:] = np.bincount(rng.integers(n, size=n), minlength=n)
    values = frequency @ gaps.transpose(1, 0, 2).reshape(n, 48)
    draws = values.reshape(DRAWS, 16, 3) / n
    worst = np.stack((draws[:, :4].min(1), draws[:, 4:].min(1)), axis=1)
    return _bounds(draws), _bounds(worst)


def audit(bank, index, pred, keep, metrics):
    """Audit only a sealed assignment whose ranking was separately checked."""
    source = _validate(bank, index, pred, keep)
    labels, invariant, korean, source_mean = _targets(bank, index)
    expected, gaps = _outcomes(pred, keep, labels, invariant, korean, source)
    source_total = expected["retainedSource"] + expected["deferredSource"]
    np.testing.assert_allclose(
        source_total,
        np.broadcast_to(source_mean, source_total.shape),
        atol=1e-12,
        rtol=0,
    )
    delta = gaps.mean(1)
    ci, minimum = _bootstrap(gaps)
    improved = bool(minimum[0, 1, 0] > 0 and delta[:4].min() >= 0)
    internal = bool(improved and minimum[1, 1, 0] > 0 and delta[4:].min() >= 0)
    expected.update(
        delta=delta, ci=ci, minCI=minimum, improved=improved, internal=internal
    )
    for name, value in expected.items():
        actual = np.asarray(metrics[name])
        if actual.shape != np.shape(value):
            raise ValueError(f"Wrong dimensions: {name}")
        if name in ("improved", "internal"):
            np.testing.assert_array_equal(
                actual, np.asarray(value), strict=True, err_msg=name
            )
        else:
            if actual.dtype.kind not in "iuf" or not np.isfinite(actual).all():
                raise ValueError(f"Invalid numerical result: {name}")
            np.testing.assert_allclose(
                actual, value, rtol=0, atol=1e-12, equal_nan=False, err_msg=name
            )
    return {
        "reproduced": True,
        "restored": True,
        "improved": improved,
        "internal": internal,
        "minCI": minimum.tolist(),
        "sourceHits": source_mean.tolist(),
    }
