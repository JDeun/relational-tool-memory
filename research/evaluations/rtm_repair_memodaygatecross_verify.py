"""R9244. Audit soft source transfer by whole histories and crossed policies."""

import numpy as np
import rtm_repair_memodaygatecross_policy as m
from rtm_repair_memodaydemandcost_verify import _percentile
from rtm_repair_memodaylater_verify import _paired
from rtm_repair_memodayonly_verify import _join, games, press

eq = np.testing.assert_array_equal


def _responses(bank, reference, labels):
    words = np.asarray(press + games).reshape(64, 5)
    eq(bank["questions"], words[:, 0])
    truth = _paired(
        923701, words[:, 1:], np.tile([1, 0, 1, 0], (64, 1)), bank["reports"]
    )
    eq(truth, labels)
    signs = _join(bank)
    eq(signs, reference["direction"])
    eq(reference["pred"], reference["scores"] > 0)
    base = np.stack([reference["scores"][0, arm] for arm in (0, 1, 3, 4)]).reshape(
        4, 2, 32, 8
    )
    eq(base[1, 0], base[1, 1])
    original = np.where(signs[0, ..., None] > 0, truth[..., 0], truth[..., 1]).reshape(
        2, 32, 8
    )
    return base, original


def _by(log, prior, policy, base, original):
    p = prior["p"]
    if (
        p.shape != (64, 4, 64, 5, 32)
        or p.dtype != np.float64
        or not np.all((p >= 0) & (p <= 1))
    ):
        raise ValueError("Invalid frozen source probabilities")
    if (
        not np.isfinite(base).all()
        or policy["base"].dtype != np.float64
        or policy["p"].dtype != np.float64
    ):
        raise ValueError("Expected finite double-precision source scores and weights")
    eq(policy["base"], base)
    eq(policy["p"], p)
    eq(p[..., 0, :], 0)
    eq(p[..., 1::2, :], np.round(p[..., 2::2, :], 12) > 0.5)
    eq(p[..., 1::2, :], log["decision"][..., :2, :])
    change = log["change"]
    if change.shape != (64, 4, 64, 32) or not np.isin(change, (0, 1)).all():
        raise ValueError("Invalid realized source reversals")
    counts = np.empty((64, 4, 32, 4, 5), np.int64)
    # When a policy changes, grade the same predictions against reversed
    # institution targets. Never negate the two answers on an agreeing pair.
    for i in range(64):
        tenant = change[i, ..., None] ^ np.arange(2)
        truth = original[tenant, np.arange(32)[:, None]][:, :, None]
        mix = p[i, ..., None, None]
        for j, values in enumerate(base):
            pair = values.transpose(1, 0, 2)
            pred = ((1 - mix) * pair + mix * pair[:, ::-1]) > 0
            counts[i, :, :, j, :] = (pred == truth).sum(axis=(1, 4, 5)).swapaxes(1, 2)
    eq(
        counts[:, :, :, 1],
        np.broadcast_to(counts[:, :, :, 1, :1], counts[:, :, :, 1].shape),
    )
    return counts


def _interval(samples):
    ordered = np.sort(samples, axis=0)
    return np.column_stack([_percentile(ordered, q) for q in (1, 39)])


def _stats(by, weights):
    if (
        weights.shape != (64, 32)
        or not np.isin(weights, (1, 9)).all()
        or np.any(weights.sum(1) != 64)
    ):
        raise ValueError("Invalid history demand")
    weights = weights.astype(np.int64)
    # Keep integer totals over all maps and primary regimes until aggregation.
    primary_counts = by[:, :3].sum(1)
    primary = np.einsum("ij,ijab->ab", weights, primary_counts) * (
        32 / (weights.sum() * 3 * 64)
    )
    exceptions = np.einsum("ij,ijab->ab", weights, by[:, 3]) * (
        32 / (weights.sum() * 64)
    )
    # Each row selects two reader/mode cells in the specified effect order.
    comparisons = (
        ((0, 2), (0, 1)),
        ((0, 4), (0, 3)),
        ((0, 2), (2, 2)),
        ((0, 2), (3, 2)),
        ((0, 1), (0, 0)),
        ((0, 4), (0, 2)),
        ((0, 2), (1, 2)),
    )
    cells = primary_counts.reshape(64, 32, 20)
    matrix = np.zeros((20, 7), np.int64)
    for j, ((a, b), (c, d)) in enumerate(comparisons):
        matrix[5 * a + b, j] = 1
        matrix[5 * c + d, j] = -1
    totals = (cells @ matrix) * weights[..., None]
    effect = primary.ravel() @ matrix
    rng = np.random.default_rng(924301)

    def multiplicity(n):
        rows = rng.integers(n, size=(4096, n))
        return np.stack([np.bincount(r, minlength=n) for r in rows])

    h = multiplicity(64)
    pol = multiplicity(32)
    # A full nonresampled set of 32 policies always weighs 64 per history.
    history = (h @ totals.sum(1)) * (32 / (64 * 64 * 3 * 64))
    # Use the actual crossed demand for this draw, not a mean of row ratios.
    demand = ((h @ weights) * pol).sum(1)
    numerator = np.column_stack([((h @ totals[..., j]) * pol).sum(1) for j in range(7)])
    cross = 32 * numerator / (3 * 64 * demand[:, None])
    return {
        "primary": primary,
        "exceptions": exceptions,
        "effect": effect,
        "historyCI": _interval(history),
        "crossCI": _interval(cross),
    }


def check(log, prior, bank, reference, labels, policy, score):
    base, original = _responses(bank, reference, labels)
    by = _by(log, prior, policy, base, original)
    if score["by"].dtype != np.int64:
        raise ValueError("Expected integer action totals")
    eq(score["by"], by)
    stats = _stats(by, log["weight"])
    for name, value in stats.items():
        if score[name].shape != value.shape or score[name].dtype.kind != "f":
            raise ValueError(f"Invalid summary {name}")
        np.testing.assert_allclose(
            score[name], value, rtol=0, atol=1e-10, equal_nan=False, err_msg=name
        )
    effect = stats["effect"]
    history = stats["historyCI"][:, 0]
    cross = stats["crossCI"][:, 0]
    signal = (effect[:2] >= 1) & (history[:2] > 0) & (cross[:2] > 0)
    candidate = np.asarray(
        signal[0] and np.all(effect[2:4] >= 8) and np.all(cross[2:4] > 0)
    )
    for name, flag in (("signal", signal), ("candidate", candidate)):
        if score[name].dtype.kind != "b" or score[name].shape != flag.shape:
            raise ValueError(f"Expected boolean {name}")
        eq(score[name], flag)
    return {
        "reproduced": np.asarray(True),
        "historyCI": stats["historyCI"],
        "crossCI": stats["crossCI"],
        "signal": signal,
        "candidate": candidate,
    }


def report():
    stages = (9214, 9231, 9237, 9239, 9242, 9243)
    return {
        "run": 9244,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in stages],
        "layout": "Checked earlier probability maps, fresh source targets, all action counts, seven paired effects and demand normalization within crossed history-policy draws.",
    }, check(
        m.soft.cap.read(9214),
        m.soft.read(9231),
        m.only.read(9237),
        m.only.read(9239),
        m.only.pairing()[1],
        m.read(9242),
        m.read(9243),
    )


if __name__ == "__main__":
    m.io.save(m.file(9244, "verify"), *report())
