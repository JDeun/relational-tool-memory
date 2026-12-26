"""R9499. Test relevance prediction and its incremental value on the same histories."""

import numpy as np
import rtm_repair_memodaytailgate_fit as m
from rtm_repair_memodaytailgate_policy import choose
from rtm_repair_memodaytwinnative_score import contrasts, counts, left_ticks


def classify(actual, predicted):
    return np.stack(
        [
            np.bincount((2 * actual + p).ravel(), minlength=4).reshape(2, 2)
            for p in predicted
        ]
    )


def gates(accuracy, gain, ci, restored):
    win = (gain[:, 0, 0] >= 8) & (ci[:, 0, 0, :, 0] > 0)
    improved = (accuracy >= 0.60) & restored & win[:, 6]
    superior = improved & win[:, 1:].all(-1) & (gain[:, 0, 1, 1:] >= -1).all(-1)
    return improved, superior


def report():
    bank = m.pair.read(9483)
    scores = m.read(9498)
    labels = m.pair.focus.labels(m.pair.read(9482)["index"]).reshape(16, 16, 2)
    actual = labels[..., 0] != labels[..., 1]
    confusion = classify(actual, scores["margin"] > 0)
    accuracy = np.trace(confusion, axis1=1, axis2=2) / actual.size
    tick = left_ticks(bank["old"], bank["prob"])
    hits, context, split = counts(
        scores["scores"], labels, tick, bank["old"], bank["truth"]
    )
    mean = context.sum(-1).mean(-1)
    gain, ci = contrasts(context)
    restored = (
        bool(m.pair.read(9491)["hooks"].all())
        and np.array_equal(tick[..., :2, :], tick[..., 2:, :])
        and np.array_equal(hits[..., :2], hits[..., 2:])
    )
    improved, superior = gates(accuracy, gain, ci, restored)
    # Only this diagnostic sees which question's answer actually differs.
    oracle = np.empty((2, 3, 2))
    for i, base in enumerate(m.pair.read(9489)["scores"]):
        yes = choose(base, actual)[0] > 0
        table = (yes[..., None] == labels).sum(-2)
        counts_by_site = table[
            tick[..., 1, :], np.arange(32) % 16, (bank["truth"] < 0).astype(int)
        ]
        oracle[i] = counts_by_site.sum(-1).mean((-2, -1))
    return {
        "run": 9499,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9482, 9483, 9489, 9491, 9498)],
        "arms": m.ARMS,
        "seed": 946101,
        "layout": "Same axes as R9490. Confusion by actual and predicted disagreement. Oracle is mean hit count using true disagreement status for the first arm, never used for selection or a gate. All timing omitted.",
    }, {
        "tick": tick,
        "hits": hits,
        "context": context,
        "split": split,
        "mean": mean,
        "gain": gain,
        "ci": ci,
        "restored": np.asarray(restored),
        "accuracy": accuracy,
        "confusion": confusion,
        "oracle": oracle,
        "improved": improved,
        "superior": superior,
    }


if __name__ == "__main__":
    m.io.save(m.file(9499, "score"), *report())
