"""R9594. Predicted relevance on two services and matched-route comparisons."""

import numpy as np
import rtm_repair_memodayselectgain_data as m
from rtm_repair_memodaytwinnative_score import contrasts


def outcomes(policy, truth, labels):
    hard, prior = policy["ticks"][[0, 2]]
    scores = policy["scores"]
    n = len(truth)
    if (
        scores.ndim != 5
        or scores.shape[0] != 2
        or scores.shape[2:] != (3, 16, 16)
        or truth.shape != (n, 2, 32)
        or hard.shape != (n, 2, 2, 4, 32)
        or not np.isin(truth, (-1, 1)).all()
        or not np.isin([hard, prior], (0, 4, 8)).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected signed hard routes, twin worlds and reader grids")
    ctx = np.arange(32) % 16
    side = (truth[:, None, :, None, :] < 0).astype(int)
    context = np.empty((2, 2, scores.shape[1], n, 16))
    groups = np.empty((*context.shape[:3], 2), np.int64)
    restored = np.array_equal(policy["ticks"][..., :2, :], policy["ticks"][..., 2:, :])
    relevant = labels[..., 0] != labels[..., 1]
    hard, prior = hard // 4, prior // 4
    for i, j in np.ndindex(scores.shape[:2]):
        strength = prior if j == 9 else hard
        correct = (scores[i, j, ..., None] > 0) == labels
        table = np.stack(
            [
                (correct & (relevant[..., None] == r)).sum(-2, dtype=np.int8)
                for r in (False, True)
            ],
            -1,
        )
        values = table[strength, ctx, side]
        restored = restored and np.array_equal(
            values[..., :2, :, :], values[..., 2:, :, :]
        )
        stale = values[..., 1, :, :]
        groups[i, :, j] = stale.sum((0, 2, 3))
        context[i, :, j] = (
            stale.sum(-1).reshape(n, 2, 2, 2, 16).sum(3).mean(2).transpose(1, 0, 2)
        )
    np.testing.assert_array_equal(context.sum((-1, -2)) * 2, groups.sum(-1))
    return context, groups, np.asarray(restored)


def evaluate(context, groups, restored, accuracy):
    gain, ci = contrasts(context)
    passed = (gain[:, 0] >= 8) & (ci[:, 0, :, 0] > 0) & (gain[:, 1] >= -1)
    valid = restored & (accuracy[:, 0] >= 0.65)
    return {
        "context": context,
        "groupSum": groups,
        "restored": restored,
        "accuracy": accuracy,
        "mean": context.sum(-1).mean(-1),
        "gain": gain,
        "ci": ci,
        "improved": valid & passed[:, [1, 2, 12]].all(-1),
        "superior": valid & passed[:, 1:].all(-1),
    }


def report():
    labels = m.focus.labels(m.read(9586)["index"]).reshape(16, 16, 2)
    policy = m.read(9593)
    accuracy = (policy["use"] == (labels[..., 0] != labels[..., 1])).mean((-1, -2))
    return {
        "run": 9594,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9586, 9587, 9593)],
        "seed": 946101,
        "arms": m.ARMS,
        "layout": "After contamination, DP, independent/shared. Gains per 512 versus each route. Group sums by same and differing endpoint labels across twin histories. Relevance accuracy over unique edges. Physical checks required.",
    }, evaluate(*outcomes(policy, m.read(9587)["truth"], labels), accuracy)


if __name__ == "__main__":
    m.io.save(m.file(9594, "score"), *report())
