"""R8390. Allocate one extra delivery question to a quarter of each panel."""

import numpy as np
import rtm_repair_memodaycost_policy as p
import rtm_repair_memodaypair_data as base

METHODS = (
    "internalValue",
    "internalUncertainty",
    "internalReverse",
    "internalUniform",
    "externalValue",
    "directValue",
    "oracleValue",
)
ARMS = (0, 0, 0, 0, 1, 2, 9)
RANKED = (0, 1, 2, 4, 5, 6)


def _allocate(policy, first):
    """Use only the first day code in each history's assigned future."""
    value, uncertainty, fork = (policy[k] for k in ("value", "uncertainty", "fork"))
    n = len(first)
    if (
        not n
        or n % 4
        or first.shape != (n, 4)
        or fork.shape != (4, n)
        or any(
            x.dtype.kind not in "iu" or not np.isin(x, np.arange(4)).all()
            for x in (first, fork)
        )
        or any(
            x.shape != (2, n, 4, 4) or x.dtype.kind != "f" or not np.isfinite(x).all()
            for x in (value, uncertainty)
        )
    ):
        raise ValueError("Invalid first receipts, panel assignments or ranking scores")
    if (np.sort(fork, axis=0) != np.arange(4)[:, None]).any() or any(
        (np.bincount(panel.astype(int), minlength=4) != n // 4).any() for panel in fork
    ):
        raise ValueError("Expected balanced panels with every future once per history")
    rows = np.arange(n)
    receipt = first[rows, fork]
    v = value[:, rows, receipt]
    u = uncertainty[:, rows, receipt, 0]
    priority = np.stack(
        (v[..., 0], u, -v[..., 0], *np.moveaxis(v[..., 1:], -1, 0)), axis=2
    )
    # Sorting histories stably keeps lower IDs first, including in reverse order.
    order = np.argsort(-priority, axis=3, kind="stable")
    assignment = np.zeros((2, 4, n, 7))
    assignment[..., 3] = 0.25
    for i, method in enumerate(RANKED):
        np.put_along_axis(
            assignment[..., method], order[:, :, i, : n // 4], 1.0, axis=2
        )
    np.testing.assert_array_equal(assignment.sum(axis=2), n // 4)
    return assignment, order


def _contrast(accuracy):
    rival = np.concatenate(
        (
            accuracy[..., 1:4],
            accuracy[..., 4:].max(axis=-1, keepdims=True),
        ),
        axis=-1,
    )
    return accuracy[..., :1] - rival


def _resample(one, gain, order):
    """Rank resampled copies by the same scores and refill the budget each time."""
    n = one.shape[2]
    samples = np.random.default_rng(838904).integers(n, size=(4096, n))
    weight = np.empty((4096, n), dtype=np.int32)
    for trial, draw in enumerate(samples):
        weight[trial] = np.bincount(draw, minlength=n)
    del samples
    # Start with the one-receipt results. The uniform policy buys each
    # eligible copy with probability 1/4 regardless of the realized sample.
    baseline = one.sum(axis=1)
    baseline[..., 3] += gain[..., 3].sum(axis=1) / 4
    totals = weight @ baseline
    for model, panel, i in np.ndindex(2, 4, len(RANKED)):
        method = RANKED[i]
        ranked = order[model, panel, i]
        benefits = gain[model, panel, ranked, method]
        # Partial summation: a capped cumulative count at rank k times
        # (gain[k] - gain[k+1]) awards the gain to each selected copy.
        # A history spanning the cutoff can consume just part of its copies.
        diff = -np.diff(benefits, append=0.0)
        if not diff.any():
            continue
        cumulative = np.take(weight, ranked, axis=1)
        np.cumsum(cumulative, axis=1, out=cumulative)
        np.minimum(cumulative, n // 4, out=cumulative)
        totals[model, :, method] += cumulative @ diff
    contrasts = _contrast(totals / (4 * n))
    return np.quantile(contrasts, [0.025, 0.975], axis=1).transpose(1, 2, 0)


def evaluate(policy, score):
    """Compare forecast policies with the same number of customer lookups."""
    receipt = score["receipt"]
    n = len(receipt)
    if receipt.shape != (n, 4, 2):
        raise ValueError("Expected two day codes per profile and future")
    assignment, order = _allocate(policy, receipt[..., 0])
    group = score["byGroup"]
    if (
        group.shape != (2, 3, n, 4, 10)
        or not np.isfinite(group).all()
        or (group < 0).any()
        or (group > 1).any()
    ):
        raise ValueError("Expected four-target accuracy in each stage and future")
    branch = group[:, :2, np.arange(n), policy["fork"]]
    both, one = (
        np.take(branch[:, stage], ARMS, axis=-1).astype(float) for stage in (0, 1)
    )
    gain = both - one
    success = one + assignment * gain
    by_panel = success.mean(axis=2)
    accuracy = by_panel.mean(axis=1)
    delta = _contrast(accuracy)
    interval = _resample(one, gain, order)
    passed = (delta >= 0.02) & (interval[..., 0] > 0)
    return {
        "assignment": assignment,
        "success": success,
        "byPanel": by_panel,
        "accuracy": accuracy,
        "delta": delta,
        "interval": interval,
        "improved": passed[:, :3].all(axis=1),
        "internal": passed.all(axis=1),
    }


def report():
    policy, score = p.read(8389), base.read(8387)
    if policy["fork"].shape != (4, 1024):
        raise ValueError("R8390 requires 1024 histories in each of four panels")
    return {
        "run": 8390,
        "registration": p.REG,
        "sources": [p.PINS[8389], p.PINS[8387]],
        "models": p.MODELS,
        "methods": METHODS,
        "arms": ARMS,
        "seed": 838904,
        "layout": (
            "Assignment and success by model, panel, history and method. "
            "Each panel gets 256 extra lookups. Uniform assignment stores "
            "marginal probabilities and expected accuracy. Ties use history ID."
        ),
        "contrasts": (
            "internalUncertainty",
            "internalReverse",
            "internalUniform",
            "bestDirect",
        ),
    }, evaluate(policy, score)


if __name__ == "__main__":
    p.io.save(p.file(8390, "score"), *report())
