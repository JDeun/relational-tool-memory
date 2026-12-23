"""Independent exact replay of delayed source choices and cache priorities."""

import numpy as np
from rtm_repair_memodayadaptive_check import _field

_PANEL = (64, 128, 8)
_ARMS = (6, *_PANEL)


def _recent(first, group, seen, source):
    """Sum released failures and trials in [t - 11, t - 4], including endpoints."""
    membership = group[..., None] == np.arange(3)
    trials = np.concatenate((membership, (seen >= 0)[..., None]), axis=-1)
    failed = trials.copy()
    failed[..., :3] &= (first != source)[..., None]
    failed[..., 3] &= seen != source
    events = np.stack((failed.sum(2), trials.sum(2)), axis=-1)
    padded = np.pad(events, ((0, 0), (11, 0), (0, 0), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, 8, axis=1)
    return windows[:, :128].sum(-1)


def _top_three(num, den, tie):
    """Count competitors with a larger rational confidence or an earlier tie."""
    other = num[..., None, :] * den[..., :, None]
    own = num[..., :, None] * den[..., None, :]
    earlier = tie[..., None, :] < tie[..., :, None]
    return ((other > own) | ((other == own) & earlier)).sum(-1) < 3


def check(public, policy, truth):
    first, second, changed = (
        _field(public, k, _PANEL) for k in ("first", "second", "changed")
    )
    tie, random = (_field(public, k, _PANEL, high=7) for k in ("tie", "randomRank"))
    for rank in (tie, random):
        if np.any(np.sort(rank, axis=-1) != np.arange(8)):
            raise ValueError("Invalid priority permutation")
    source = _field(truth, "source", _PANEL)
    probe = _field(truth, "probe", _PANEL)
    calls = _field(policy, "calls", _PANEL)
    seen = _field(policy, "seen", _PANEL, low=-1)
    choice = _field(policy, "choice", _ARMS)
    paired = _field(policy, "paired", _ARMS)
    counts = _field(policy, "counts", (64, 128, 4, 2), high=64)
    group = np.where(first != second, 0, 2 - changed)
    rank = group * 8 + tie
    query = rank <= np.partition(rank, 2, axis=-1)[..., 2:3]
    eq = np.testing.assert_array_equal
    eq(calls, query, err_msg="calls")
    eq(seen, np.where(query, probe, -1), err_msg="seen")
    eq(counts, _recent(first, group, seen, source), err_msg="released counts")

    # Doubling the denominator permits an exact half even for odd trial counts.
    failures, trials = counts[..., 0] + 1, counts[..., 1] + 2
    n = np.take_along_axis(trials, group, axis=2)
    old_den = 2 * n
    old_bad = np.minimum(2 * np.take_along_axis(failures, group, axis=2), n)
    fresh_den = np.where(query, trials[..., 3:4], 2)
    fresh_bad = np.where(query, failures[..., 3:4], 1)

    def compare(arm, selected, confidence, total):
        eq(choice[arm], selected, err_msg=f"choice arm {arm}")
        eq(paired[arm], _top_three(confidence, total, tie), err_msg=f"paired arm {arm}")

    compare(0, first, old_den - old_bad, old_den)
    lower = query & (fresh_bad * old_den < old_bad * fresh_den)
    for arm, use in ((1, query), (2, lower)):
        den = np.where(use, fresh_den, old_den)
        bad = np.where(use, fresh_bad, old_bad)
        compare(arm, np.where(use, seen, first), den - bad, den)

    # Score source zero and source one directly. Unobserved probes are
    # uninformative under both models, as are adverse probes in the ignore arm.
    prior_zero = np.where(first == 0, old_den - old_bad, old_bad)
    for arm in (3, 4):
        ignored = ~query | ((arm == 3) & (2 * fresh_bad >= fresh_den))
        like_zero = np.where(seen == 0, fresh_den - fresh_bad, fresh_bad)
        zero = prior_zero * np.where(ignored, 1, like_zero)
        one = (old_den - prior_zero) * np.where(ignored, 1, fresh_den - like_zero)
        decision = np.where(zero == one, first, one > zero)
        compare(arm, decision, np.maximum(zero, one), zero + one)
    eq(choice[5], choice[4], err_msg="random routing choices")
    eq(paired[5], random < 3, err_msg="random routing")
