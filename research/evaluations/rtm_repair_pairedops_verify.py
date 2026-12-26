"""R7248. Independently count signed sums and verify the clean votes."""

from collections import Counter

import numpy as np
import rtm_repair_pairedops_score as score
from rtm_repair_gainpair_check import rebuild

io, PINS, p = score.io, score.PINS, score.p
DEST = p.file(7248, "verify")


def tail(changes):
    counts = Counter({0: 1})
    for value in changes:
        next_counts = Counter()
        for total, n in counts.items():
            next_counts[total + value] += n
            next_counts[total - value] += n
        counts = next_counts
    return sum(n for t, n in counts.items() if t >= sum(changes)) / (2 ** len(changes))


def check(choice, index):
    hit = np.empty((3, 2, 5, 8))
    for panel, g in np.ndindex(3, 8):
        mask = index[panel, :, 0] == g
        if mask.sum() != 16:
            raise ValueError("Missing operation")
        votes = choice[panel][..., mask]
        target = np.where(index[panel, mask, 2], -1, 1)
        hit[panel, :, :, g] = (votes == target).sum(-1) + (votes == 0).sum(-1) / 2
    delta = np.stack([hit[:, :, 2] - hit[:, :, j] for j in (1, 3, 4)], 2)
    signs = np.stack([(np.sign(delta) == s).sum(-1) for s in (1, 0, -1)], -1)
    total = hit.sum(-1)
    net = delta.sum(-1)
    prob = np.array([[tail(x) for x in row] for row in delta[-1]])
    adjusted = np.zeros_like(prob)
    for q in np.unique(prob):
        adjusted[prob >= q] = np.maximum(
            adjusted[prob >= q], min(1, q * (prob >= q).sum())
        )
    ok = (net[-1] > 0) & (adjusted <= 0.05)
    return {
        "hit": hit,
        "delta": delta,
        "total": total,
        "net": net,
        "signs": signs,
        "pooledTotal": total.sum(0),
        "pooledNet": net.sum(0),
        "pooledSigns": signs.sum(0),
        "p": prob,
        "holm": adjusted,
        "accepted": ok,
        "both": np.asarray(ok.all()),
    }


def report():
    choice = io.load(p.DEST, PINS[7246])["choice"]
    result = io.load(score.DEST, PINS[7247])
    indices = []
    for j, (n, src) in enumerate(p.PANELS):
        data = io.load(src.DEST, PINS[n])
        indices.append(data["index"])
        bank = io.load(src.file(n + 3, "policy"), PINS[n + 3])["bank"]
        for m, name in enumerate(src.MODELS):
            raw = io.load(src.file(n + 1 + m, name), PINS[n + 1 + m])
            direct = rebuild(data, raw)[0, 29]
            if not np.array_equal(
                choice[j, m], np.vstack((bank[m, 0, [13, 45, 46, 47]], direct))
            ):
                raise ValueError("Different clean votes")
    expected = check(choice, np.stack(indices))
    if result.keys() != expected.keys() or any(
        not np.array_equal(result[k], v) for k, v in expected.items()
    ):
        raise ValueError("Different operation counts or adjusted probabilities")
    return {
        "run": 7248,
        "registration": p.REG,
        "sources": [PINS[i] for n, _ in p.PANELS for i in range(n, n + 4)]
        + [PINS[7246], PINS[7247]],
        "layout": "Independently reconstructed direct votes, integer half-points, a signed-sum distribution by dynamic programming and a tied-rank Holm adjustment.",
    }, {
        "matched": np.array([choice.size, expected["hit"].size]),
        **{k: expected[k] for k in ("p", "holm", "accepted", "both")},
    }


if __name__ == "__main__":
    io.save(DEST, *report())
