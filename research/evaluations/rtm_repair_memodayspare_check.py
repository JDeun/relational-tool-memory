"""R8794. Replay exploration, spare monitoring and one-query recovery."""

import numpy as np
from rtm_repair_memodayadaptive_check import _field, _improves
from rtm_repair_memodaymonitor_check import _LOG, _PANEL, _recent


def check(public, logs, truth):
    """Verify all decisions using only released windows of the recorded events."""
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
    if np.any(np.sort(tie, axis=-1) != np.arange(8)):
        raise ValueError("Invalid tie priorities")
    if np.any(changed.sum(-1) != 4):
        raise ValueError("Expected four changed policies per batch")
    eq = np.testing.assert_array_equal
    eq(seen, np.where(calls, probe, -1), err_msg="seen")
    eq(choice, np.where(use, seen, first), err_msg="choice")

    group = np.where(first != second, 0, 2 - changed)
    rank = 8 * group + tie
    better = rank[..., None, :] < rank[..., :, None]
    priority = better.sum(-1)
    best = priority == 0
    stable = group == 2
    # Stable agreements sort last, so their first rank is the count of
    # non-stable items. Without one, monitoring falls back to top priority.
    start = (~stable).sum(-1, keepdims=True)
    monitor = np.where(start < 8, priority == start, best)
    membership = group[..., None] == np.arange(3)
    wrong = (membership & (first != source)[..., None]).sum(2)
    counts = membership.sum(2)
    eq(calls[0], priority < 3, err_msg="calls arm 0")
    eq(use[0], priority < 3, err_msg="use arm 0")

    for arm, width in enumerate((16, 4, 16, 4, 16, 4), start=1):
        observed = seen[arm] != -1
        failed = observed & (seen[arm] != source)
        improved = _improves(
            _recent(wrong, width, 4),
            _recent(counts, width, 4),
            _recent(failed.sum(-1, keepdims=True), width, 4),
            _recent(observed.sum(-1, keepdims=True), width, 4),
            cost=False,
        )
        eligible = np.take_along_axis(improved, group, axis=-1)
        ahead = (better & eligible[..., None, :]).sum(-1)
        adopt = eligible & (ahead < 3)
        spare = ~eligible.any(-1, keepdims=True)
        if arm >= 5:
            # Count matches only for true monitoring. An adopted stable
            # answer and a fallback on a non-stable item cast no vote.
            matched = stable & observed & (use[arm] == 0) & (seen[arm] == first)
            votes = _recent(matched.sum(-1, keepdims=True), 4, 1)
            adopt |= spare & (votes >= 3) & best & ~stable
        fallback = best if arm <= 2 else monitor
        query = adopt | (~adopt.any(-1, keepdims=True) & fallback)
        eq(calls[arm], query, err_msg=f"calls arm {arm}")
        eq(use[arm], adopt, err_msg=f"use arm {arm}")
    return np.asarray([choice.size, calls.sum()], dtype=np.int64)
