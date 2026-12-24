"""R9568. Compare posterior action, rounding, stale, neutral and last-read routes."""

import numpy as np
import rtm_repair_memodayresolve_policy as m
from rtm_repair_memodaytwinnative_score import contrasts


def compare(scores, labels, truth, ticks, groups, hooks):
    n = len(truth)
    ctx = np.arange(32) % 16
    side = (truth[:, None, :, None, :] < 0).astype(int)
    shape = (2, 5, 2, 5)
    context = np.empty((*shape, n, 16))
    sums = np.empty((*shape, 6), np.int64)
    restored = np.array_equal(ticks[..., :2, :], ticks[..., 2:, :]) and np.array_equal(
        groups[..., :2, :], groups[..., 2:, :]
    )
    counts = np.stack(
        [np.bincount(groups[:, j, :, 1].ravel(), minlength=6) for j in range(2)]
    )
    for model, reader in np.ndindex(2, 5):
        correct = (scores[model, reader, ..., None] > 0) == labels
        # [policy, history, shared, twin, phase, site]
        values = correct.sum(-2, dtype=np.int8)[ticks, ctx, side]
        restored = restored and np.array_equal(values[..., :2, :], values[..., 2:, :])
        stale = values[..., 1, :]
        context[model, reader] = (
            stale.reshape(5, n, 2, 2, 2, 16).sum(-2).mean(3).transpose(2, 0, 1, 3)
        )
        for group in range(6):
            sums[model, reader, :, :, group] = (
                (stale * (groups[..., 1, :] == group)).sum((1, 3, 4)).T
            )
    gain, ci = contrasts(context)
    passed = (
        (gain[:, :, 0, 1] >= 1) & (ci[:, :, 0, 1, 0] > 0) & (gain[:, :, 1, 1] >= -1)
    )
    mean = context.sum(-1).mean(-1)
    np.testing.assert_array_equal(sums.sum(-1), mean * (2 * n))
    return {
        "mean": mean,
        "context": context,
        "gain": gain,
        "ci": ci,
        "groupSum": sums,
        "groupN": counts,
        "restored": np.asarray(restored),
        "improved": passed & restored & hooks[:, None],
    }


def report():
    route = m.read(9567)
    labels = m.w.focus.labels(m.w.read(9550)["index"]).reshape(16, 16, 2)
    scores = m.w.read(9557)["scores"][:, m.READERS]
    return {
        "run": 9568,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9550, 9551, 9557, 9559, 9567)],
        "readers": m.READERS,
        "policies": m.POLICIES,
        "seed": 946101,
        "layout": "Reader, cache regime, policy per model. Stale correct totals by six observable groups; groupN counts sites not items. Paired contrasts relative to hard choice.",
    }, compare(
        scores,
        labels,
        m.w.read(9551)["truth"],
        route["ticks"],
        route["groups"],
        m.w.read(9559)["hooks"],
    )


if __name__ == "__main__":
    m.io.save(m.file(9568, "score"), *report())
