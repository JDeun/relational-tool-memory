"""R9625. Matched tests of learned corrections and evidence-specific directions."""

import numpy as np
import rtm_repair_memodaycausewrite_data as m
from rtm_repair_memodaytwinnative_score import contrasts


def outcomes(policy, truth, labels):
    n = len(truth)
    ticks, cause, prior = [policy[k] for k in ("ticks", "cause", "prior")]
    if (
        any(
            v.shape != (n, 2, 2, 4, 32) or v.dtype != np.uint8 or v.max() > 2
            for v in (ticks, cause, prior)
        )
        or not np.isin(truth, (-1, 1)).all()
    ):
        raise ValueError("Expected directional indices and signed truth")
    restored = all(
        np.array_equal(v[..., :2, :], v[..., 2:, :]) for v in (ticks, cause, prior)
    )
    scores = policy["scores"]
    ctx = np.arange(32) % 16
    side = (truth[:, None, :, None, :] < 0).astype(int)
    context = np.empty((2, 2, len(m.ARMS), n, 16))
    groups = np.empty((*context.shape[:3], 2), np.int64)
    relevant = labels[..., 0] != labels[..., 1]
    for model, arm in np.ndindex(2, len(m.ARMS)):
        correct = (scores[model, arm, ..., None] > 0) == labels
        table = np.stack(
            [
                (correct & (relevant[..., None] == r)).sum(-2, dtype=np.int8)
                for r in (False, True)
            ],
            -1,
        )
        values = table[cause, prior if arm == 12 else ticks, ctx, side]
        restored = restored and np.array_equal(
            values[..., :2, :, :], values[..., 2:, :, :]
        )
        stale = values[..., 1, :, :]
        groups[model, :, arm] = stale.sum((0, 2, 3))
        context[model, :, arm] = (
            stale.sum(-1).reshape(n, 2, 2, 2, 16).sum(3).mean(2).transpose(1, 0, 2)
        )
    np.testing.assert_array_equal(context.sum((-1, -2)) * 2, groups.sum(-1))
    return context, groups, np.asarray(restored)


def evaluate(context, groups, restored):
    gain, ci = contrasts(context)
    valid = (ci[:, 0, :, 0] > 0) & (gain[:, 1] >= -1)
    big = valid & (gain[:, 0] >= 8)
    small = valid & (gain[:, 0] >= 1)
    return {
        "context": context,
        "groupSum": groups,
        "mean": context.sum(-1).mean(-1),
        "gain": gain,
        "ci": ci,
        "restored": restored,
        "conditioned": restored & small[:, [10, 11]].all(1),
        "improved": restored & big[:, [2, 14]].all(1),
        "direct": restored & big[:, 3:8].all(1),
        "superior": restored & big[:, 1:].all(1),
    }


def report():
    labels = m.focus.labels(m.read(9617)["index"]).reshape(16, 16, 2)
    return {
        "run": 9625,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9617, 9618, 9624)],
        "seed": 946101,
        "arms": m.ARMS,
        "layout": "Paired stale independent/shared DP histories. 512 decisions per world. Gains are candidate minus listed path. Totals by equal/different report answers. Physical verification required.",
    }, evaluate(*outcomes(m.read(9624), m.read(9618)["truth"], labels))


if __name__ == "__main__":
    m.io.save(m.file(9625, "score"), *report())
