"""R6354. Reveal held target receipts only after the choice and reply locks."""

import numpy as np
import rtm_repair_dual_probe as probe
from rtm_repair_midpoint_score import evaluate

policy = probe.policy
PINS = probe.PINS
io = probe.io
data = probe.data
DEST = data.file(6354, "score")
LOCK = "6ca265fe73f4544d3ed894349e17d5ab85b3ee8b"


def key(a):
    pairs = data.language.PAIRS
    table = {
        data.notice.prompts(f, pairs[f][k][j], data.tools)[0]: (f, k, j)
        for f, k, j in np.ndindex(6, 4, 2)
    }
    if len(table) != 48 or set(a["current"][:, 0]) != set(table):
        raise ValueError("Held alignment")
    family, k, topic = np.array([table[p] for p in a["current"][:, 0]]).T
    np.testing.assert_array_equal(family, a["family"])
    order = np.argsort(8 * family + 2 * k + topic)
    return topic, order.reshape(24, 2), k % 2


def gates(mean, hits, paired, families):
    x = mean[:, :, 0]
    checks = np.stack(
        [
            x - mean[:, :, 1] >= 0.005 - 1e-12,
            x - mean[:, :, 4] >= 0.005 - 1e-12,
            x - mean[:, :, 5] >= 0.03 - 1e-12,
            x >= mean[:, :, 2:4].max(-1) - 1e-12,
            paired[:, :, 0] - paired[:, :, 1] >= 1,
            (hits[:, :, 0] - hits[:, :, 1]).min(-1) >= -1,
            x - mean[:, :, policy.EXTERNAL].max(-1) >= 0.01 - 1e-12,
            (families[:, :, 0] - families[:, :, policy.EXTERNAL].max(2)).min(-1)
            >= -0.02 - 1e-12,
        ],
        -1,
    )
    return checks


def report():
    a = io.load(data.DEST, PINS[6347])
    q = io.load(probe.DEST, PINS[6353])
    p = io.load(policy.DEST, PINS[6352])
    law = io.load(policy.previous.ex.dev.DEST, PINS[6311])["law"].mean(0)
    rates = io.load(policy.previous.DEST, PINS[6339])["rates"]
    target = np.array(
        [data.tools.call(f, j, t, "target") for f, j, t in np.ndindex(6, 2, 2)]
    ).reshape(6, 2, 2, 2)
    if (target[:, :, 0, 1] == target[:, :, 1, 1]).any() or (
        target[:, :, 0, 0] != target[:, :, 1, 0]
    ).any():
        raise ValueError("Ambiguous target")
    for prev in (a, q):
        if (prev["book"][..., 0] == target[..., 0]).any():
            raise ValueError("Input repeated")
    topic, pairs, language = key(a)
    correct = np.empty((6, 2, 4, 4), bool)
    for f, j, old, now in np.ndindex(6, 2, 4, 4):
        lookup = target[f, :, :, 1]
        prediction = q["prediction"][f, j, old, now]
        correct[f, j, old, now] = np.array_equal(
            lookup[np.arange(2), prediction], lookup[np.arange(2), a["cases"][now]]
        )
    values = evaluate(a, {"topic": topic, "rates": rates}, correct, law, p["choice"])
    mean = values.mean((-1, -2))
    families = np.stack(
        [values[..., a["family"] == f, :].mean((-1, -2)) for f in range(6)], -1
    )
    if (abs(mean[:, :, :1] - mean) > p["tight"] + 1e-11).any():
        raise ValueError("Broken pre-key bound")
    semantic = p["scores"][..., 0, :] @ law.sum(-1)
    hit = (semantic < 0) == topic
    paired = hit[..., pairs].all(-1).sum(-1)
    hits = np.stack([hit[..., language == lang].sum(-1) for lang in range(2)], -1)
    checks = gates(mean, hits, paired, families)
    return {
        "run": 6354,
        "registration": data.REG,
        "freeze": LOCK,
        "arms": policy.ARMS,
        "calls": 24,
        "sources": [PINS[k] for k in (6311, 6339, 6347, 6352, 6353)],
        "layout": "Exact successful reconstruction after one actual probe by model, seed, arm, ticket and rate. First six checks for improvement, all eight for distinct advantage. Semantic hits by language on forward links only.",
    }, {
        "rates": rates,
        "target": target,
        "topic": topic,
        "language": language,
        "pairs": pairs,
        "correct": correct,
        "value": values,
        "mean": mean,
        "families": families,
        "semantic": semantic,
        "hits": hits,
        "paired": paired,
        "checks": checks,
        "eligible": checks[..., :6].all(-1),
        "distinct": checks.all(-1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
