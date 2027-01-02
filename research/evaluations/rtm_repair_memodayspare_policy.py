"""R8791. Monitor only when the regular allocator has nothing to adopt."""

import numpy as np
import rtm_repair_memodayspare_data as data
from rtm_repair_memodayadaptive_policy import category
from rtm_repair_memodaymonitor_policy import top


def decide(groups, tie, totals, agreements):
    rank = groups * 8 + tie
    first = rank == rank.min(1, keepdims=True)
    monitor = top(rank, groups == 2, 1)
    watch = np.where(monitor.any(1, keepdims=True), monitor, first)
    calls = np.zeros((7, *groups.shape), bool)
    use = np.zeros_like(calls)
    calls[0] = use[0] = top(rank, np.ones_like(first), 3)
    checked = np.zeros_like(calls)
    for k in range(1, 7):
        past = totals[k, np.arange(len(groups))[:, None], groups]
        query = totals[k, :, None, 3]
        eligible = (past[..., 0] + 1) * (query[..., 1] + 2) > (query[..., 0] + 1) * (
            past[..., 1] + 2
        )
        unused = ~eligible.any(1, keepdims=True)
        use[k] = top(rank, eligible, 3)
        if k >= 5:
            ready = agreements[:, k].sum(0)[:, None] >= 3
            use[k] |= unused & ready & first & (groups != 2)
        calls[k] = np.where(
            use[k].any(1, keepdims=True), use[k], first if k < 3 else watch
        )
        if k >= 3:
            checked[k] = calls[k] & ~use[k] & monitor
    return calls, use, checked


def stream(public, events, *, selector=decide):
    first = public["first"]
    groups = category(first, public["second"], public["changed"])
    logs = []
    totals = np.zeros((7, len(first), 4, 2), np.int64)
    past = []
    agreements = np.zeros((4, 7, len(first)), bool)
    for t in range(first.shape[1]):
        source = next(events)
        u = t - data.DELAY
        if (source is None) != (u < 0):
            raise ValueError("Invalid release time")
        if u >= 0:
            item = np.zeros_like(totals)
            for c in range(3):
                member = groups[:, u] == c
                item[:, :, c, 0] = (member & (first[:, u] != source)).sum(1)
                item[:, :, c, 1] = member.sum(1)
            observed = logs[u]["seen"]
            item[:, :, 3, 0] = ((observed != -1) & (observed != source)).sum(2)
            item[:, :, 3, 1] = (observed != -1).sum(2)
            totals += item
            past.append(item)
            for length, arms in ((4, [2, 4, 6]), (16, [1, 3, 5])):
                if len(past) > length:
                    totals[arms] -= past[-1 - length][arms]
            if len(past) > 16:
                past.pop(0)
        calls, use, checked = selector(
            groups[:, t], public["tie"][:, t], totals, agreements
        )
        seen = events.send(calls)
        if not np.array_equal(seen >= 0, calls) or np.any(use & ~calls):
            raise ValueError("Unexpected outcome access")
        choice = np.where(use, seen, first[:, t])
        agreements[t % 4] = (checked & (seen == first[:, t])).any(2)
        logs.append({"calls": calls, "use": use, "seen": seen, "choice": choice})
    return {k: np.stack([r[k] for r in logs], axis=2).astype(np.int8) for k in logs[0]}


def report():
    with data.channel() as events:
        logs = stream(data.read(8790), events)
    return {
        "run": 8791,
        "registration": data.REG,
        "sources": [data.PINS[8790]],
        "arms": data.ARMS,
        "layout": "A monitoring query may only replace a single unused exploration when no query qualified for immediate use.",
    }, logs


if __name__ == "__main__":
    data.io.save(data.file(8791, "policy"), *report())
