"""R9395. Empirical value of replacing the eighth novel probe with a reread."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayuniquereply_data as prior
from rtm_prefix_locks import PINS
from rtm_repair_memodayprobeagain_measure import rank

REG = "72928e215eacb700464b3355e229bb43db743d48"
NAMES = ["fit", "data", "measure", "score", "verify"]


def file(n, label):
    if n not in range(9395, 9400) or label != NAMES[n - 9395]:
        raise ValueError("Invalid memodayeighthvalue stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayeighthvalue-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9395]), PINS[n])


def decide(probe, old, now, masks):
    vote = probe * now * (old != now)
    left = (vote * masks).sum(1)
    right = vote.sum() - left
    k = (np.abs(left) + np.abs(right)).argmax()
    prefer = np.where(masks[k], left[k], right[k]) > 0
    return np.where(probe != 0, probe, np.where(prefer, now, old))


def candidate(first, order, old, now, masks):
    initial = order[:7]
    v = (first * now * (old != now))[initial]
    contributions = np.where(
        masks[:, initial, None] == np.array([False, True]), v[None, :, None], 0
    )
    full = contributions.sum(1)
    omitted = full[:, None] - contributions
    by_split = np.abs(omitted).sum(2)
    support = by_split.max(0)
    if (
        np.abs(full).sum(1).max() >= 6
        or np.count_nonzero(v) != 7
        or np.count_nonzero(support == 6) != 1
    ):
        return -1, 0
    j = int(support.argmax())
    return j, 8 * int(abs(v.sum() - v[j]) == 6) + 4 * int((by_split[:, j] == 6).all())


def bucket(first, order, old, now, masks, j, base):
    if j < 0:
        return -1
    probes = np.tile(first, (4, 1))
    probes[1, order[j]] *= -1
    probes[2:, order[7]] = [1, -1]
    vote = probes * now * (old != now)
    left = vote @ masks.T
    right = vote.sum(1, keepdims=True) - left
    k = (np.abs(left) + np.abs(right)).argmax(1)
    use = (
        np.where(masks[k], left[np.arange(4), k, None], right[np.arange(4), k, None])
        > 0
    )
    states = np.where(probes != 0, probes, np.where(use, now, old))
    diff = np.count_nonzero(states[::2] != states[1::2], axis=1)
    return base + 2 * int(diff[0] >= 2) + int(diff[1] >= 2)


def report():
    bank, live = prior.read(9356), prior.read(9357)
    count = np.zeros(16, np.int64)
    reward = np.zeros_like(count)
    for i in range(128):
        masks = np.stack((np.arange(32) < 16, live["group"][i]))
        order, old, now = rank(bank["totals"][i], bank["tie"][i])
        for w, c in np.ndindex(6, 3):
            first = live["first"][i, w, c]
            j, base = candidate(first, order, old, now, masks)
            np.testing.assert_equal(live["last"][i, w, c, 2], order[7 if j < 0 else j])
            cell = bucket(first, order, old, now, masks, j, base)
            if cell < 0:
                continue
            good = (live["sign"][i, w, c] == bank["truth"][i, w]).sum(-1)
            count[cell] += 1
            reward[cell] += good[2] - good[0]
    return {
        "run": 9395,
        "registration": REG,
        "sources": [PINS[n] for n in (9356, 9357)],
        "layout": "Strict eligible cells. Count and sum of measured repeat minus novel relation hits. Only positive totals trigger a reread.",
    }, {"count": count, "reward": reward}


if __name__ == "__main__":
    io.save(file(9395, "fit"), *report())
