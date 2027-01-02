"""R8802. Rebuild each delayed decision and every outstanding recovery probe."""

import numpy as np
from rtm_repair_memodayadaptive_check import _field, _improves
from rtm_repair_memodaymonitor_check import _LOG, _PANEL, _recent


def _triggers(ready):
    """A signal at t blocks only that stream's next three possible signals."""
    fired = np.zeros_like(ready, dtype=bool)
    for t in range(ready.shape[1]):
        outstanding = fired[:, max(0, t - 3) : t].any(axis=1)
        fired[:, t] = ready[:, t] & ~outstanding
    return fired


def check(public, logs, truth):
    """Reconstruct a single 96-stream panel without trusting reported triggers."""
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
    trigger = _field(logs, "trigger", (2, *_PANEL[:2]))
    if np.any(np.sort(tie, axis=-1) != np.arange(8)):
        raise ValueError("Invalid tie priorities")
    if np.any(changed.sum(-1) != 4):
        raise ValueError("Expected four changed policies per batch")
    eq = np.testing.assert_array_equal
    eq(seen, np.where(calls, probe, -1), err_msg="seen")
    eq(choice, np.where(use, seen, first), err_msg="choice")

    group = np.where(first != second, 0, 2 - changed)
    rank = group * 8 + tie
    precedes = rank[..., None, :] < rank[..., :, None]
    priority = precedes.sum(-1)
    best = priority == 0
    stable = group == 2
    watch = stable & ~np.any(precedes & stable[..., None, :], axis=-1)
    fallback = np.where(watch.any(-1, keepdims=True), watch, best)
    membership = group[..., None] == np.arange(3)
    wrong = (membership & (first != source)[..., None]).sum(2)
    count = membership.sum(2)
    eq(calls[0], priority < 3, err_msg="calls arm 0")
    eq(use[0], priority < 3, err_msg="use arm 0")

    for arm, width in enumerate((16, 4, 16, 4, 16, 4), start=1):
        observed = seen[arm] != -1
        errors = observed & (seen[arm] != source)
        improved = _improves(
            _recent(wrong, width, 4),
            _recent(count, width, 4),
            _recent(errors.sum(-1, keepdims=True), width, 4),
            _recent(observed.sum(-1, keepdims=True), width, 4),
            cost=False,
        )
        eligible = np.take_along_axis(improved, group, axis=-1)
        ahead = (precedes & eligible[..., None, :]).sum(-1)
        adopt = eligible & (ahead < 3)
        if arm >= 5:
            # Only a spare, non-adopted check of the highest-priority stable
            # agreement votes. The current observation cannot vote for itself.
            spare = ~eligible.any(-1)
            matched = watch & spare[..., None] & (seen[arm] == first)
            votes = _recent(matched.sum(-1, keepdims=True), 4, 1)[..., 0]
            candidate = best & ~stable
            fired = _triggers(spare & (votes >= 3) & candidate.any(-1))
            eq(trigger[arm - 5], fired, err_msg=f"trigger arm {arm}")
            adopt |= fired[..., None] & candidate
        query = adopt | (
            ~adopt.any(-1, keepdims=True) & (best if arm <= 2 else fallback)
        )
        eq(calls[arm], query, err_msg=f"calls arm {arm}")
        eq(use[arm], adopt, err_msg=f"use arm {arm}")
    return np.asarray([choice.size, calls.sum()], dtype=np.int64)
