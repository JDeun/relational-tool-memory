"""Verify R8770 delayed selections directly from the recorded observation log."""

import numpy as np

_PANEL = (48, 128, 8)
_LOG = (7, *_PANEL)


def _field(record, key, shape, low=0, high=1):
    value = np.asarray(record[key])
    if (
        value.shape != shape
        or value.dtype.kind not in "iu"
        or np.any((value < low) | (value > high))
    ):
        raise ValueError(f"Malformed {key}")
    return value.astype(np.int64, copy=False)


def _available(counts, rolling):
    """Count released events in [0,t-4] or [max(0,t-19),t-4], inclusive."""
    prefix = np.zeros((48, 129, counts.shape[-1]), dtype=np.int64)
    np.cumsum(counts, axis=1, out=prefix[:, 1:])
    stop = np.maximum(0, np.arange(128) - 3)
    totals = prefix[:, stop]
    if rolling:
        totals -= prefix[:, np.maximum(0, stop - 16)]
    return totals


def _improves(first_wrong, first_n, probe_wrong, probe_n, cost):
    # Cross-multiply both Beta(1,1) means. Equality never justifies adoption.
    a, b = first_n + 2, probe_n + 2
    gap = (first_wrong + 1) * b - (probe_wrong + 1) * a
    return 10 * gap > a * b if cost else gap > 0


def check(public, logs, truth):
    """Verify every decision, including the cases queried solely to learn."""
    first = _field(public, "first", _PANEL)
    second = _field(public, "second", _PANEL)
    changed = _field(public, "changed", _PANEL)
    tie = _field(public, "tie", _PANEL, high=7)
    source = _field(truth, "source", _PANEL)
    probe = _field(truth, "probe", _PANEL)
    calls = _field(logs, "calls", _LOG)
    use = _field(logs, "use", _LOG)
    seen = _field(logs, "seen", _LOG, low=-1)
    choice = _field(logs, "choice", _LOG)
    if not np.all(np.sort(tie, axis=-1) == np.arange(8)):
        raise ValueError("Tie priorities must be permutations")
    if not np.all(changed.sum(axis=-1) == 4):
        raise ValueError("Expected four version changes per group")
    np.testing.assert_array_equal(seen, np.where(calls, probe, -1), err_msg="seen")
    np.testing.assert_array_equal(choice, np.where(use, seen, first), err_msg="choice")

    group = np.where(first != second, 0, np.where(changed, 1, 2))
    rank = 8 * group + tie
    # For each item, count how many eligible alternatives precede it. This
    # avoids relying on the online selector's sorting and update operations.
    precedes = rank[..., None, :] < rank[..., :, None]
    ahead = precedes.sum(-1)
    categories = group[..., None] == np.arange(3)
    count = categories.sum(2)
    wrong = (categories & (first != source)[..., None]).sum(2)

    for arm in range(7):
        if arm == 0:
            adopt = np.zeros_like(first, dtype=bool)
        elif arm == 1:
            adopt = tie < 3
        elif arm == 2:
            adopt = ahead < 3
        else:
            rolling = arm >= 4
            # Probe error pools categories within one stream and arm. Only
            # queried events contribute, including prior forced exploration.
            observed = seen[arm] != -1
            bad = observed & (seen[arm] != source)
            eligible_by_group = _improves(
                _available(wrong, rolling),
                _available(count, rolling),
                _available(bad.sum(-1, keepdims=True), rolling),
                _available(observed.sum(-1, keepdims=True), rolling),
                cost=arm == 6,
            )
            eligible = np.take_along_axis(eligible_by_group, group, axis=-1)
            higher = np.count_nonzero(precedes & eligible[..., None, :], axis=-1)
            adopt = eligible & (higher < 3)
        query = adopt
        if arm in (5, 6):
            query = adopt | (~adopt.any(-1, keepdims=True) & (ahead == 0))
        np.testing.assert_array_equal(calls[arm], query, err_msg=f"calls arm {arm}")
        np.testing.assert_array_equal(use[arm], adopt, err_msg=f"use arm {arm}")
    return np.asarray([choice.size, calls.sum()], dtype=np.int64)
