"""R7116. Check each reachable policy state and mixture from actual replies."""

import numpy as np
import rtm_repair_oneaudit_score as score
from rtm_repair_oneaudit_check import rebuild
from rtm_repair_tagbank_tools import execute

p = score.p
io, PINS = p.io, p.PINS
DEST = p.file(7116, "verify")


def totals(decision, index, passed):
    target = np.array([1, -1])[index[:, 2]]
    correct = decision == target
    tie = decision == 0
    counts = []
    for k in range(8):
        which = index[:, 0] == k
        counts.append(correct[..., which].sum((2, 5)) * 2 + tie[..., which].sum((2, 5)))
    count = np.stack(counts)
    mass = np.array(
        [[7, 1, 1, 1], [10, 0, 0, 0], [8, 0, 1, 1], [5, 3, 1, 1], [0, 0, 5, 5]]
    )
    piece = np.stack([(count * w[:, None, None]).sum(2) for w in mass], 1)
    all_counts = piece.sum(0)

    def gap(x):
        direct = x[..., 1:].reshape(5, 2, -1).max(-1)
        baselines = np.stack(
            [
                x[:, :, 0, 0],
                x[:, :, 1, 0],
                np.maximum.reduce([x[:, :, k, 0] for k in (2, 3, 4)]),
                direct,
            ],
            -1,
        )
        return x[:, :, 5, 0, None] - baselines

    d = gap(all_counts)
    leave = np.stack([gap(all_counts - y) for y in piece])
    ok = (d[0] * 100 >= 5120) & (leave[:, 0] > 0).all(0) & passed[:, None]
    return {
        "world": count.sum(0) / 512,
        "mean": all_counts / 5120,
        "byGroup": piece / 640,
        "delta": d / 5120,
        "leave": leave / 4480,
        "accepted": ok,
        "both": ok.all(0),
    }


def report():
    data = io.load(p.prev.src.DEST, PINS[7108])
    fixed = io.load(p.prev.DEST, PINS[7111])
    chosen = io.load(p.DEST, PINS[7114])
    result = io.load(score.DEST, PINS[7115])
    c, state, live, pred = rebuild(data, fixed)
    for k, v in (("conflict", c), ("state", state), ("live", live), ("decision", pred)):
        if not np.array_equal(chosen[k], v):
            raise ValueError(f"Mismatch in {k}")
    for slot, v in np.ndindex(16, 2):
        x = data["historyExample"][slot * 4 + v, 0]
        if execute(slot // 2, 0, x) != chosen["historyReply"][slot, v]:
            raise ValueError("Changed historical reply")
    for j, (x, _) in enumerate(data["example"]):
        if execute(data["index"][j, 0], 0, x) != chosen["liveReply"][j]:
            raise ValueError("Changed live reply")
    slots = data["index"][:, :2] @ np.array([2, 1])
    live_count = np.stack([live[..., slots == i].sum(-1) for i in range(16)], -1)
    past = np.zeros_like(live_count)
    past[:, :, 2:5] = 1
    past[:, :, 5] = (c <= 0)[:, None, :]
    calls = live_count + past
    if calls[:, :, 0].any() or not (calls[:, :, 1:] == 1).all():
        raise ValueError("Invalid budget")
    alt = totals(pred, data["index"], fixed["passed"])
    if set(alt) != set(result) or any(
        not np.array_equal(x, result[k]) for k, x in alt.items()
    ):
        raise ValueError("Incorrect score or verdict")
    return {
        "run": 7116,
        "registration": p.REG,
        "sources": [PINS[k] for k in (7108, 7111, 7114, 7115)],
        "layout": "Replay with independent signed comparisons, recounted responses and frequencies in tenths. Per-branch past and live usage by world, tested variant, policy and slot. Matched is the count of replayed selections, not independent samples.",
    }, {
        "matched": np.array(pred.size),
        "hist": past,
        "live": live_count,
        "both": alt["both"],
        "restored": (state == 0).mean(-1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
