"""R9410. Enumerate cache faults and reconstruct the seven-site intervention limit."""

import numpy as np
import rtm_repair_memodayuniquereply_audit as strict
from rtm_repair_memodaylatentgroup_audit import _array, _group, _rank

eq = np.testing.assert_array_equal


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)


def _distribution(bits, sites, affected, hidden):
    """Marginalize over current changes without reading the realized partition."""
    valid = ~bits[:, ~affected].any(axis=1)
    institution = sites < 16
    prob = np.zeros((6, 128))
    for world, group in ((0, hidden), (5, institution)):
        for side in (False, True):
            flips = affected & (group == side)
            prob[world] += 0.5 * (bits == flips).all(axis=1)

    # A uniformly selected half of each institution is in the changing group.
    # Unaffected sites supply no membership information and consume no draw.
    prob[1] = valid
    for members in (institution, ~institution):
        remaining = np.full(128, 8, dtype=np.int64)
        for step, j in enumerate(np.flatnonzero(members & affected)):
            total = 16 - step
            change = bits[:, j]
            prob[1] *= np.where(change, remaining, total - remaining) / total
            remaining -= change
    prob[2] = valid / (1 << np.count_nonzero(affected))
    prob[3] = (bits == affected).all(axis=1)
    prob[4, 0] = 1
    _close(prob.sum(axis=1), 1)
    return prob


def _policy(bits, sites, baseline, old, recent, group):
    institution = np.arange(32) < 16
    masks = np.array([[institution, ~institution], [group, ~group]])
    first = np.zeros((128, 32), dtype=np.int8)
    first[:, sites[:7]] = np.where(bits, -baseline, baseline)
    # R9359's targeted arm ignores the random rank.
    chosen = strict._last(first, sites, 0, old, recent, masks)[:, 2]
    ranks = np.full(32, -1, dtype=np.int8)
    ranks[sites[:7]] = np.arange(7)
    return ranks[chosen]


def _events(prob, choice):
    """Push clean mass forward over every faulty rank and faulty code."""
    clean = np.arange(128)
    joint = np.zeros((6, 128, 7, 2))
    for j, first_stale in np.ndindex(7, 2):
        observed = clean ^ (first_stale << j)
        joint[:, observed, j, first_stale] += prob / 14
    _close(joint.sum(axis=(1, 2)), 0.5)
    # Only probing the damaged rank changes its direction. The no-op action
    # has zero payoff even when all seven replacements have negative value.
    harm, help_ = joint[..., 0], joint[..., 1]
    net = help_ - harm
    eligible = choice >= 0
    return np.column_stack(
        (
            help_.max(axis=2).sum(axis=1) / 0.5,
            np.maximum(net.max(axis=2), 0).sum(axis=1),
            net[:, eligible, choice[eligible]].sum(axis=1),
            net[:, eligible].mean(axis=2).sum(axis=1),
        )
    )


def check(bank, live, data, score):
    """Check the prior on clean bit strings, prefix rule and local effects."""
    baseline = _array(bank, "oldTruth", (128, 32), np.int8)
    affected = _array(bank, "affected", baseline.shape, np.bool_)
    hidden = _array(bank, "hidden", baseline.shape, np.bool_)
    order = _array(live, "order", (128, 8), np.int64)
    groups = _array(live, "group", baseline.shape, np.bool_)
    prob = _array(data, "prob", (128, 6, 128), np.float64)
    choice = _array(data, "choice", (128, 128), np.int8)
    metrics = _array(score, "metrics", (128, 6, 4), np.float64)
    if not np.isin(baseline, (-1, 1)).all() or (prob < 0).any():
        raise ValueError("Invalid historical directions or probability mass")
    bits = ((np.arange(128)[:, None] >> np.arange(7)) & 1).astype(bool)
    for i in range(128):
        old, recent, ranked = _rank(bank["totals"][i], bank["tie"][i])
        group = _group(bank["episodes"][i].astype(np.int64))
        eq(order[i], ranked)
        eq(groups[i], group)
        sites = order[i, :7]
        prior = _distribution(bits, sites, affected[i, sites], hidden[i, sites])
        policy = _policy(bits, order[i], baseline[i, sites], old, recent, group)
        _close(prob[i], prior)
        eq(choice[i], policy)
        expected = _events(prior, policy)
        _close(metrics[i], expected)
        if affected[i, sites].all():
            _close(metrics[i, 2], [1 / 7, 0, 0, 0])
        if (metrics[i, :, 2:] > metrics[i, :, 1:2] + 1e-12).any():
            raise ValueError("A feasible policy exceeded the local oracle")
