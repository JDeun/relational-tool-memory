"""R6854. Reconstruct change forecasts and both possible one-check decisions."""

import numpy as np

TOL = 1e-12
BLOCK = 512


def adaptive(history):
    """Integrate each segment under a symmetric Dirichlet law.

    Prefix evidence sums all partitions by their last boundary. Only the
    first observation starts a segment with probability one. The next
    forecast includes a fresh segment even after observing a stable prefix.
    """
    n, t = history.shape
    if not 1 <= t <= 24:
        raise ValueError("Expected one to 24 past transitions")
    hazard = 1 / 12
    prefix = np.zeros((n, t + 1, 4), dtype=np.int16)
    prefix[:, 1:] = np.eye(4, dtype=np.int16)[history].cumsum(1)
    half = np.r_[1.0, np.cumprod(np.arange(t) + 0.5)]
    total = np.r_[1.0, np.cumprod(np.arange(t) + 2.0)]
    survive = (1 - hazard) ** np.arange(t)
    start = np.full(t, hazard)
    start[0] = 1
    evidence = np.ones((n, t + 1))
    for end in range(1, t + 1):
        counts = prefix[:, end : end + 1] - prefix[:, :end]
        # Ordered sequence likelihood: product of rising half-counts divided
        # by the rising total concentration, without a multinomial coefficient.
        segment = half[counts].prod(-1) / total[end:0:-1]
        joint = evidence[:, :end] * start[:end] * survive[:end][::-1] * segment
        evidence[:, end] = joint.sum(1)
    posterior = joint / evidence[:, -1:]
    prediction = (counts + 0.5) / (counts.sum(-1, keepdims=True) + 2)
    return hazard / 4 + (1 - hazard) * (posterior[..., None] * prediction).sum(1)


def distributions(history):
    """Forecast 00, 01, 10, 11 for adaptive, cumulative, recent and product."""
    if (
        history.ndim < 1
        or not history.size
        or history.dtype.kind not in "iu"
        or history.min() < 0
        or history.max() > 3
    ):
        raise ValueError("Invalid two-bit transitions")
    flat = history.reshape(-1, history.shape[-1])
    result = np.empty((len(flat), 4, 4))
    for offset in range(0, len(flat), BLOCK):
        h = flat[offset : offset + BLOCK]
        joint = adaptive(h)
        table = joint.reshape(-1, 2, 2)
        independent = (table.sum(2)[:, :, None] * table.sum(1)[:, None, :]).reshape(
            -1, 4
        )
        prior = []
        for records in (h, h[:, -4:]):
            counts = (records[..., None] == np.arange(4)).sum(1)
            prior.append((counts + 0.5) / (records.shape[-1] + 2))
        result[offset : offset + len(h)] = np.stack(
            (joint, *prior, independent), axis=1
        )
    return result.reshape(*history.shape[:-1], 4, 4)


def decisions(dist, probability, ticket_pair):
    """One panel and scenario. Evaluate both conditional predictions per check."""
    if (
        dist.ndim != 4
        or dist.shape[-2:] != (4, 4)
        or probability.ndim != 3
        or ticket_pair.shape != probability.shape[-1:]
        or ticket_pair.dtype.kind not in "iu"
        or not np.array_equal(np.sort(ticket_pair), np.repeat(np.arange(len(dist)), 2))
        or not np.isfinite(dist).all()
        or (dist < 0).any()
        or not np.isfinite(probability).all()
        or (probability < 0).any()
        or (probability > 1).any()
    ):
        raise ValueError("Invalid action inputs or ticket-to-pair map")
    np.testing.assert_allclose(dist.sum(-1), 1, atol=TOL, rtol=0)
    priority = probability[..., None]
    left = 0.2 + 0.6 * priority
    shape = (*probability.shape[:2], 5, len(ticket_pair), dist.shape[1])
    select = np.empty(shape, dtype=np.uint8)
    other = np.empty((*shape, 2), dtype=np.uint8)
    for method, forecast in enumerate((0, 1, 2, 3, 0)):
        # The priority-only rule uses the adaptive joint for the second bit.
        table = dist[ticket_pair, :, forecast, :].reshape(len(ticket_pair), -1, 2, 2)
        answers, risk = [], []
        for axis in range(2):
            # Rows index the observed XOR, columns the unobserved XOR.
            rows = table if axis == 0 else table.swapaxes(-1, -2)
            keep, flip = rows[..., 0], rows[..., 1]
            answers.append(flip - keep > TOL)
            risk.append(np.minimum(keep, flip).sum(-1))
        if method == 4:
            right = np.broadcast_to(priority < 0.5 - TOL, shape[:2] + shape[3:])
        else:
            right = (1 - left) * risk[0] - left * risk[1] > TOL
        select[:, :, method] = right
        other[:, :, method] = np.where(right[..., None], answers[1], answers[0])
    joint = dist[..., 0, :].reshape(*dist.shape[:2], 2, 2)
    marginals = np.stack((joint.sum(-1), joint.sum(-2)), axis=-2)
    skip = marginals[..., 1] - marginals[..., 0] > TOL
    return select, other, skip.astype(np.uint8)


def verify(data, policy):
    history = data["history"]
    probability = policy["probability"]
    shape = (2, 4, 2, 6, 5, 48, 64)
    if (
        history.shape != (2, 4, 24, 64, 24)
        or probability.shape != (2, 6, 48)
        or policy["dist"].shape != (2, 4, 24, 64, 4, 4)
        or policy["dist"].dtype.kind != "f"
        or not np.isfinite(policy["dist"]).all()
        or policy["select"].shape != shape
        or policy["other"].shape != (*shape, 2)
        or policy["skip"].shape != (2, 4, 24, 64, 2)
        or any(policy[k].dtype != np.uint8 for k in ("select", "other", "skip"))
    ):
        raise ValueError("Incomplete forecast or counterfactual action panel")
    expected = distributions(history)
    error = np.abs(expected - policy["dist"]).max((2, 3, 5))
    if error.max() > TOL:
        raise ValueError("Forecast disagrees with integrated segment likelihoods")
    for i, j in np.ndindex(2, 4):
        values = decisions(expected[i, j], probability, data["ticketPair"])
        for name, computed in zip(("select", "other", "skip"), values, strict=True):
            np.testing.assert_array_equal(
                policy[name][i, j],
                computed,
                err_msg=f"{name} in panel {i}, scenario {j}",
            )
    return {
        "distributionError": error,
        "maxError": np.asarray(error.max()),
        "checked": np.asarray([policy[k].size for k in ("select", "other", "skip")]),
        "passed": np.asarray(True),
    }


def report():
    import rtm_repair_dualcheck_data as src

    data = src.io.load(src.DEST, src.PINS[6851])
    policy = src.io.load(src.file(6853, "aligned"), src.PINS[6853])
    prior = src.io.load(src.prior.file(6847, "policy"), src.PINS[6847])
    np.testing.assert_array_equal(policy["probability"], prior["probability"])
    return {
        "run": 6854,
        "registration": src.REG,
        "sources": [src.PINS[k] for k in (6847, 6851, 6853)],
        "freeze": src.PINS[6853],
        "layout": (
            "Maximum error per panel, scenario and distribution over all pairs, paths "
            "and four states. Checked counts selected checks, both conditional answers "
            "and both no-check bits. Segment integration, priority replay and action "
            "checks use no evaluation outcomes."
        ),
    }, verify(data, policy)


if __name__ == "__main__":
    import rtm_repair_dualcheck_data as src

    src.io.save(src.file(6854, "verify"), *report())
