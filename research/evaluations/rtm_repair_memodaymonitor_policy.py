"""R8786. Use only previous stable-agreement checks as immediate evidence."""

import numpy as np
import rtm_repair_memodaymonitor_data as data
from rtm_repair_memodayadaptive_policy import category


def top(rank, eligible, limit):
    order = np.where(eligible, rank, 64).argsort(1).argsort(1)
    return eligible & (order < limit)


def decide(groups, tie, totals, alarms):
    rank = groups * 8 + tie
    sentinel = top(rank, groups == 2, 1)
    rest = ~sentinel
    slots = 3 - sentinel.sum(1, keepdims=True)
    first3 = top(rank, np.ones_like(rest), 3)
    monitored = sentinel | top(rank, rest, slots)
    calls = np.zeros((7, *groups.shape), bool)
    use = np.zeros_like(calls)
    use[0] = calls[0] = first3
    warn = (alarms == 1).sum(0)[:, None] >= 3
    clear = (alarms == 0).sum(0)[:, None] >= 3
    for k in range(1, 7):
        history = totals[k, np.arange(len(groups))[:, None], groups]
        fresh = totals[k, :, None, 3]
        valid = (history[..., 0] + 1) * (fresh[..., 1] + 2) > (fresh[..., 0] + 1) * (
            history[..., 1] + 2
        )
        if k >= 5:
            valid = (~warn) & np.where(clear, groups != 2, valid)
        if k <= 2:
            use[k] = top(rank, valid, 3)
            calls[k] = use[k]
        elif k <= 5:
            calls[k] = monitored
            use[k] = monitored & rest & valid
        else:
            use[k] = top(rank, rest & valid, slots)
            calls[k] = use[k] | sentinel
        calls[k] |= ~calls[k].any(1, keepdims=True) & (
            rank == rank.min(1, keepdims=True)
        )
    return calls, use, sentinel


def stream(public, events):
    first = public["first"]
    groups = category(first, public["second"], public["changed"])
    logs = []
    totals = np.zeros((7, len(first), 4, 2), np.int64)
    past = []
    alarms = np.full((4, len(first)), -1, np.int8)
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
            for length, arms in ((4, [2, 4]), (16, [1, 3, 5, 6])):
                if len(past) > length:
                    totals[arms] -= past[-1 - length][arms]
            if len(past) > 16:
                past.pop(0)
        calls, use, sentinel = decide(groups[:, t], public["tie"][:, t], totals, alarms)
        seen = events.send(calls)
        if not np.array_equal(seen >= 0, calls) or np.any(use & ~calls):
            raise ValueError("Unobserved response")
        choice = np.where(use, seen, first[:, t])
        # Each monitor arm made its own query. Restrict shared feedback to
        # the sentinel (identical for all four) after the current decision.
        if not np.all(seen[3:, sentinel] == seen[3, sentinel]):
            raise ValueError("Unmatched diagnostic responses")
        alarms[t % 4] = np.where(
            sentinel.any(1), (sentinel & (seen[3] != first[:, t])).any(1), -1
        )
        logs.append({"calls": calls, "use": use, "seen": seen, "choice": choice})
    return {k: np.stack([r[k] for r in logs], axis=2).astype(np.int8) for k in logs[0]}


def report():
    with data.channel() as events:
        logs = stream(data.read(8785), events)
    return {
        "run": 8786,
        "registration": data.REG,
        "sources": [data.PINS[8785]],
        "arms": data.ARMS,
        "layout": "Arm, stream, batch, policy. Separate logs for every arm. The first three monitor methods see identical orders and results.",
    }, logs


if __name__ == "__main__":
    data.io.save(data.file(8786, "policy"), *report())
