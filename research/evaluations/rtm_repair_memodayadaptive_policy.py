"""R8771. Lock selections and answers using only released feedback."""

import numpy as np
import rtm_repair_memodayadaptive_data as data


def category(first, second, changed):
    return np.where(first != second, 0, 2 - changed.astype(np.int64))


def decide(tie, groups, counts):
    """counts is (arm, stream, three history classes + probe, failures / trials)."""
    order = groups * 8 + tie
    choose = order.argsort(axis=1).argsort(axis=1)
    calls = np.zeros((7, *tie.shape), dtype=bool)
    calls[1] = tie < 3
    calls[2] = choose < 3
    use = calls.copy()
    for k in range(3, 7):
        history = counts[k, np.arange(len(groups))[:, None], groups]
        fresh = counts[k, :, None, 3]
        num = (history[..., 0] + 1) * (fresh[..., 1] + 2) - (fresh[..., 0] + 1) * (
            history[..., 1] + 2
        )
        den = (history[..., 1] + 2) * (fresh[..., 1] + 2)
        eligible = 10 * num > den if k == 6 else num > 0
        rank = np.where(eligible, order, 100).argsort(axis=1).argsort(axis=1)
        use[k] = eligible & (rank < 3)
        calls[k] = use[k]
        if k >= 5:
            calls[k] |= (choose == 0) & ~use[k].any(1, keepdims=True)
    return calls, use


def stream(public, events):
    first = public["first"]
    groups = category(first, public["second"], public["changed"])
    history = []
    totals = np.zeros((len(data.ARMS), first.shape[0], 4, 2), dtype=np.int64)
    window = []
    for t in range(first.shape[1]):
        source = next(events)
        u = t - data.DELAY
        if u >= 0:
            if source is None:
                raise ValueError("Missing delayed receipt")
            item = np.zeros_like(totals)
            for c in range(3):
                match = groups[:, u] == c
                item[:, :, c, 0] = (match & (first[:, u] != source)).sum(1)
                item[:, :, c, 1] = match.sum(1)
            observed = history[u]["seen"]
            item[:, :, 3, 0] = ((observed != -1) & (observed != source)).sum(2)
            item[:, :, 3, 1] = (observed != -1).sum(2)
            totals += item
            window.append(item)
            if len(window) > 16:
                totals[4:] -= window.pop(0)[4:]
        elif source is not None:
            raise ValueError("Early receipt")
        calls, use = decide(public["tie"][:, t], groups[:, t], totals)
        seen = events.send(calls)
        if not np.array_equal(seen >= 0, calls):
            raise ValueError("Unexpected observation")
        choice = np.where(use, seen, first[:, t])
        history.append({"calls": calls, "use": use, "seen": seen, "choice": choice})
    return {
        k: np.stack([d[k] for d in history], axis=2).astype(np.int8) for k in history[0]
    }


def report():
    with data.channel() as events:
        logs = stream(data.read(8770), events)
    return {
        "run": 8771,
        "registration": data.REG,
        "sources": [data.PINS[8770]],
        "arms": data.ARMS,
        "layout": "Arm x stream x batch x policy. Calls made, probe outcomes adopted, observed source (-1 for no call), chosen source.",
    }, logs


if __name__ == "__main__":
    data.io.save(data.file(8771, "policy"), *report())
