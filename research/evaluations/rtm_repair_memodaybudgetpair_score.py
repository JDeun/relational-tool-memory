"""R8824. How many right answers are gained by using paired caches after a probe?"""

import numpy as np
import rtm_repair_memodaybudgetpair_data as data
import rtm_repair_memodaypush_data as room
import rtm_repair_memodayserve_data as locker


def compare(w, pred, wall, tokens, called, target):
    if (
        pred.shape != (3, 64, 4)
        or wall.shape != (3, 64)
        or tokens.shape != wall.shape
        or np.any(wall <= 0)
        or not np.isfinite(wall).all()
    ):
        raise ValueError("Expected direct, copy and paired measurements")
    if (
        np.any(tokens[0])
        or (tokens[1] <= 0).any()
        or np.any(tokens[2] != 2 * tokens[1])
    ):
        raise ValueError("Invalid token budget")
    correct = pred == target
    active = correct[0].all(1)
    np.testing.assert_array_equal(active, correct[0].any(1))
    checked = called.astype(bool)
    if not active[checked].all():
        raise ValueError("Unexpected noisy probe")
    groups = np.stack([checked, ~checked & active, ~checked & ~active])
    gain = groups.astype(int) @ (correct[2] & ~correct[1]).sum(1)
    loss = groups.astype(int) @ (correct[1] & ~correct[2]).sum(1)

    def average(values):
        return np.einsum("ipa,ap->i", w, values)

    hits = average(correct.sum(-1))
    ms = average(wall)
    usage = average(tokens)
    np.testing.assert_allclose(usage[3:], usage[3], rtol=0, atol=1e-8)
    rate = 1000 * hits / ms
    return {
        "hits": hits,
        "tokens": usage,
        "wallMs": ms,
        "goodput": rate,
        "gain": gain,
        "loss": loss,
        "passed": (
            (hits[3] - hits[4] >= 5.12) & (ms[3] <= 1.02 * ms[4]) & (rate[3] > rate[4])
        ),
    }


def report():
    weights = data.read(8823)["weights"]
    cells = []
    for i, (study, n) in enumerate(((locker, 8763), (room, 8813))):
        called = study.read(n)["calls"]
        target = study.read(n + 5)["target"]
        rows = []
        for m in range(2):
            raw = study.read(n + 2 + m)
            if i == 0:
                arms = [raw[key][1, [0, 2, 4]] for key in ("pred", "wallMs", "tokens")]
            else:
                arms = [
                    raw[key][[0, 1, 3]] for key in ("timedPred", "wallMs", "tokens")
                ]
            rows.append(compare(weights[i], *arms, called, target))
        cells.append(rows)
    return {
        "run": 8824,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (8763, 8765, 8766, 8768, 8813, 8815, 8816, 8818, 8823)
        ],
        "layout": "Task, backbone, method. Expected sums and ratio of expected hits to expected wall time. Gain/loss per verified, unverified correct, unverified incorrect source on all-pair vs all-copy. Timing is a replay of separately measured responses.",
    }, {k: np.stack([[r[k] for r in c] for c in cells]) for k in cells[0][0]}


if __name__ == "__main__":
    data.io.save(data.file(8824, "score"), *report())
