"""R8789. Replay every monitor decision from its recorded observations."""

import numpy as np
from rtm_repair_memodayadaptive_check import _field

_PANEL = (96, 128, 8)
_LOG = (7, *_PANEL)


def _recent(events, width, delay):
    """At batch t include the last width batches through t-delay, inclusive."""
    prefix = np.zeros((96, 129, events.shape[-1]), dtype=np.int64)
    np.cumsum(events, axis=1, out=prefix[:, 1:])
    stop = np.maximum(0, np.arange(128) + 1 - delay)
    return prefix[:, stop] - prefix[:, np.maximum(0, stop - width)]


def check(public, logs, truth):
    """Validate calls, observed bits, adoption and final choices without a simulator."""
    first = _field(public, "first", _PANEL)
    second = _field(public, "second", _PANEL)
    changed = _field(public, "changed", _PANEL)
    tie = _field(public, "tie", _PANEL, high=7)
    source = _field(truth, "source", _PANEL)
    probe = _field(truth, "probe", _PANEL)
    calls = _field(logs, "calls", _LOG)
    seen = _field(logs, "seen", _LOG, low=-1)
    use = _field(logs, "use", _LOG)
    choice = _field(logs, "choice", _LOG)
    if not np.all(np.sort(tie, axis=-1) == np.arange(8)):
        raise ValueError("Invalid tie priorities")
    if np.any(changed.sum(-1) != 4):
        raise ValueError("Expected four version changes per batch")
    eq = np.testing.assert_array_equal
    eq(seen, np.where(calls, probe, -1), err_msg="seen")
    eq(choice, np.where(use, seen, first), err_msg="choice")

    group = np.where(first != second, 0, np.where(changed, 1, 2))
    rank = 8 * group + tie
    before = rank[..., None, :] < rank[..., :, None]

    def top(candidates, limit):
        ahead = (before & candidates[..., None, :]).sum(-1)
        return candidates & (ahead < limit)

    ahead = before.sum(-1)
    sentinel = top(group == 2, 1)
    remaining = 3 - sentinel.sum(-1, keepdims=True)
    monitored = sentinel | top(~sentinel, remaining)
    member = group[..., None] == np.arange(3)
    count = member.sum(2)
    wrong = (member & (first != source)[..., None]).sum(2)
    for arm, width in enumerate((0, 16, 4, 16, 4, 16, 16)):
        if arm == 0:
            query = adopt = ahead < 3
        else:
            # Cross-multiply the two Beta(1,1) posterior means. The query
            # risk includes all released observations, even if never used.
            observed = seen[arm] != -1
            errors = observed & (seen[arm] != source)
            old_bad = 1 + _recent(wrong, width, 4)
            old_n = 2 + _recent(count, width, 4)
            new_bad = 1 + _recent(errors.sum(-1, keepdims=True), width, 4)
            new_n = 2 + _recent(observed.sum(-1, keepdims=True), width, 4)
            eligible = np.take_along_axis(
                old_bad * new_n > new_bad * old_n, group, axis=-1
            )
            if arm >= 5:
                # Missing sentinels are neither matches nor mismatches.
                same = (sentinel & (seen[arm] == first)).sum(-1, keepdims=True)
                different = (sentinel & (seen[arm] != first)).sum(-1, keepdims=True)
                eligible = np.where(_recent(same, 4, 1) >= 3, group < 2, eligible)
                eligible &= _recent(different, 4, 1) < 3

            if 3 <= arm <= 5:
                query = monitored
                adopt = eligible & monitored & ~sentinel
            else:
                reserved = sentinel if arm == 6 else np.zeros_like(sentinel)
                adopt = top(eligible & ~reserved, remaining if arm == 6 else 3)
                query = adopt | reserved
                query |= ~query.any(-1, keepdims=True) & (ahead == 0)
        eq(calls[arm], query, err_msg=f"calls arm {arm}")
        eq(use[arm], adopt, err_msg=f"use arm {arm}")
    return np.asarray([choice.size, calls.sum()], dtype=np.int64)
