"""R9575. Separate more decisive source selection from stronger internal movement."""

import numpy as np
import rtm_repair_memodayboost_data as m
from rtm_repair_memodaytwinnative_score import contrasts


def choices(ticks):
    hard, rounded, prior, neutral, last = ticks
    if not np.isin(hard, (0, 4, 8)).all():
        raise ValueError("Expected hard source choices")
    high = hard // 4
    # Each entry identifies its measured grid, arm, and strength selector.
    return [
        ("boost", 0, high),
        ("pred", 0, hard),
        ("pred", 2, neutral),
        *(("boost", j, high) for j in range(3, 8)),
        ("boost", 0, 2 - high),
        ("pred", 0, prior),
        ("pred", 0, rounded),
        *(("pred", j, hard) for j in range(3, 8)),
        ("boost", 1, high),
        ("pred", 1, hard),
        ("pred", 0, last),
        *(("pred", j, rounded) for j in range(3, 8)),
        ("pred", 1, rounded),
    ]


def outcomes(policy, truth, labels):
    n = len(truth)
    ctx = np.arange(32) % 16
    side = (truth[:, None, :, None, :] < 0).astype(int)
    context = np.zeros((2, 2, len(m.ARMS), n, 16))
    groups = np.zeros((2, 2, len(m.ARMS), 2), np.int64)
    routes = choices(policy["ticks"])
    assert len(routes) == len(m.ARMS)
    restored = np.array_equal(policy["ticks"][..., :2, :], policy["ticks"][..., 2:, :])
    relevant = labels[..., 0] != labels[..., 1]
    for i, j in np.ndindex(2, len(routes)):
        key, arm, strength = routes[j]
        correct = (policy[key][i, arm, ..., None] > 0) == labels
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


def evaluate(context, groups, restored):
    gain, ci = contrasts(context)
    action, interval = contrasts(context[:, :, [1, 10]])
    hard = action[..., 1]
    hard_ci = interval[..., 1, :]
    passed = (gain[:, 0] >= 8) & (ci[:, 0, :, 0] > 0) & (gain[:, 1] >= -1)
    return {
        "context": context,
        "mean": context.sum(-1).mean(-1),
        "groupSum": groups,
        "gain": gain,
        "ci": ci,
        "hardGain": hard,
        "hardCI": hard_ci,
        "restored": restored,
        "replicated": restored
        & (hard[:, 0] >= 1)
        & (hard_ci[:, 0, 0] > 0)
        & (hard[:, 1] >= -1),
        "improved": restored & passed[:, [1, 2, 16]].all(-1),
        "superior": restored & passed[:, 1:].all(-1),
    }


def report():
    labels = m.focus.labels(m.read(9570)["index"]).reshape(16, 16, 2)
    data = outcomes(m.read(9574), m.read(9571)["truth"], labels)
    return {
        "run": 9575,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9570, 9571, 9574)],
        "seed": 946101,
        "arms": m.ARMS,
        "layout": "Model, independent/shared, path and paired history by context. hardGain is unamplified hard minus rounded. Other gains are amplified minus each path. Group totals by same versus different endpoint labels are descriptive. Requires physical checks.",
    }, evaluate(*data)


if __name__ == "__main__":
    m.io.save(m.file(9575, "score"), *report())
