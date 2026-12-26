"""R8388. Reconstruct the SQL worlds and recount conditional two-probe forecasts."""

import numpy as np
from rtm_repair_memomatrix_recount import _verify


def _truth(public, score):
    """Reproduce the PCG64 calls and four potential outcomes without SQLite."""
    n = len(public["h"])
    rng = np.random.default_rng(838302)
    a = rng.integers(4, size=(n, 4, 8))
    b = rng.integers(4, size=n)
    exceptions = rng.integers(4, size=(n, 8)) == 0
    same = a[np.arange(n), b]
    h = (same + exceptions * rng.integers(1, 4, size=(n, 8))) % 4
    _verify(public, {"a": a, "h": h})
    switched = (b + rng.integers(1, 4, size=n)) % 4
    other = a[np.arange(n), switched]
    y = np.stack((same, h, other, np.where(exceptions, h, other)), axis=1)
    flags = exceptions[:, 4:]
    _verify(
        score,
        {
            "b": b,
            "d": np.column_stack((b, b, switched, switched)),
            "retain": np.broadcast_to(np.arange(4)[:, None] % 2, y.shape),
            "y": y,
            "exception": flags,
            "exceptionCount": np.array([(~flags).sum(), flags.sum()]),
        },
    )
    return y, flags


def _branches(public, policy, score, y):
    n = len(y)
    first, second = public["first"], public["second"]
    if (
        first.shape != (n,)
        or second.shape != (n, 4)
        or np.any(first[:, None] == second)
    ):
        raise AssertionError("Invalid two-question tree")
    if any(
        x.dtype.kind not in "iu" or not np.isin(x, np.arange(4)).all()
        for x in (first, second)
    ):
        raise AssertionError("Invalid question index")
    _verify(policy, {"first": first, "second": second})
    r = np.take_along_axis(y, first[:, None, None], axis=2)[..., 0]
    follow = np.take_along_axis(second, r, axis=1)
    s = np.take_along_axis(y, follow[..., None], axis=2)[..., 0]
    _verify(
        score, {"first": first, "second": second, "receipt": np.stack((r, s), axis=-1)}
    )
    if not (policy["mass"][np.arange(n)[:, None], r, s] > 0).all():
        raise AssertionError("Observed path is impossible under the frozen tree")
    leaves = np.arange(5, 21).reshape(4, 4)
    return np.stack((leaves[r, s], r + 1, np.zeros_like(s)))


def _bootstrap(hit, flags):
    """Bootstrap per-account differences. Reselect the hardest direct contrast."""
    n = len(flags)
    samples = np.random.default_rng(838304).integers(n, size=(4096, n))
    weight = np.ones((4097, n), dtype=float)
    for trial, draw in enumerate(samples):
        weight[trial] = np.bincount(draw, minlength=n)
    del samples
    # Last row counts the original sample. Replicates with no exceptional
    # targets have no defined conditional accuracy on exceptions.
    support = weight @ flags.sum(axis=1)
    eligible = support > 0
    if not eligible[-1] or not eligible[:-1].any():
        raise AssertionError("Cannot estimate restoration on an empty subset")
    overall = np.empty((2, 4097, 6))
    subset = np.empty((2, eligible.sum(), 2))
    for j in range(2):
        totals = hit[j, 0].sum(axis=(1, 2))
        single = hit[j, 1, ..., 0].sum(axis=(1, 2))
        alternatives = np.column_stack(
            (totals[:, [3, 4, 5, 6]], single, totals[:, [1, 2, 7, 8, 9]])
        )
        differences = weight @ (totals[:, :1] - alternatives)
        overall[j, :, :5] = differences[:, :5] / (n * 16)
        overall[j, :, 5] = differences[:, 5:].min(axis=1) / (n * 16)
        for fork in (0, 1):
            correct = hit[j, :2, :, fork, :, 0] & flags
            change = correct[0].sum(axis=1) - correct[1].sum(axis=1)
            subset[j, :, fork] = (weight @ change)[eligible] / support[eligible]

    def limits(values):
        return np.percentile(values[:, :-1], (2.5, 97.5), axis=1).transpose(1, 2, 0)

    return {
        "delta": overall[:, -1],
        "interval": limits(overall),
        "exceptionDelta": subset[:, -1],
        "exceptionInterval": limits(subset),
    }


def recount(public, policy, score):
    """Check all saved labels, branches, scores, intervals and statistical gates."""
    y, flags = _truth(public, score)
    n = len(y)
    branches = _branches(public, policy, score, y)
    p = policy["p"]
    if p.shape != (2, n, 21, 4, 10, 4) or not np.isfinite(p).all() or (p < 0).any():
        raise AssertionError("Invalid day probabilities")
    np.testing.assert_allclose(p.sum(-1, dtype=float), 1, atol=2e-7, rtol=0)
    table = p.reshape(2, n * 21, 4, 10, 4)
    decision = np.empty((2, 3, n, 4, 4, 10), dtype=np.uint8)
    squared = np.empty((2, 3, n, 4, 10))
    for fork in range(4):
        index = branches[:, :, fork] + 21 * np.arange(n)
        forecast = table[:, index].astype(float)
        decision[:, :, :, fork] = forecast.argmax(axis=-1)
        actual = y[:, fork, 4:][None, None, ..., None, None]
        probability = np.take_along_axis(forecast, actual, axis=-1)[..., 0]
        losses = 1 + (forecast**2).sum(axis=-1) - 2 * probability
        squared[:, :, :, fork] = losses.mean(axis=3)
    _verify(score, {"decision": decision})
    hits = decision == y[None, None, :, :, 4:, None]
    copied = decision == public["h"][None, None, :, None, 4:, None]
    forks = hits.sum(axis=(2, 4))
    counts = forks.sum(axis=2)
    brier = squared.mean(axis=(2, 3))

    def split(array):
        by_fork = array.swapaxes(2, 3)
        rates = np.zeros((2, 3, 4, 2, 10))
        for index, mask in enumerate((~flags, flags)):
            if mask.any():
                rates[:, :, :, index] = by_fork[:, :, :, mask].mean(axis=3)
        return rates

    intervals = _bootstrap(hits, flags)
    _verify(
        score,
        {
            **intervals,
            "accuracy": counts / (16 * n),
            "byFork": forks / (4 * n),
            "byGroup": hits.mean(axis=4),
            "byGroupBrier": squared,
            "byForkBrier": squared.mean(axis=2),
            "brier": brier,
            "copy": split(copied),
            "byException": split(hits),
            "ceiling": np.stack([policy["ceiling"]] * 2),
        },
        atol=1e-12,
    )
    passed = (intervals["delta"] >= 0.02) & (intervals["interval"][..., 0] > 0)
    lower = intervals["exceptionInterval"][..., 0]
    _verify(
        score,
        {
            "improved": passed[:, 4],
            "selective": (
                (intervals["exceptionDelta"][:, 0] >= 0.10)
                & (lower[:, 0] > 0)
                & (lower[:, 1] >= -0.02)
            ),
            "internal": passed.all(axis=1),
        },
    )
    return {"counts": counts, "forkCounts": forks, "brier": brier, **intervals}
