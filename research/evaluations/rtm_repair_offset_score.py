"""R6311. Reveal held targets only after committing the inspection responses."""

import numpy as np
import rtm_repair_offset_probe as probe
import rtm_repair_stream_score as stream

policy = probe.policy
data = probe.data
PINS = probe.PINS
io = probe.io
DEST = data.file(6311, "score")
LOCK = "42acfca5fff5bfaeccebc1c8fc6fbfd216a84471"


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
    return topic, order.reshape(24, 2)


def gates(hits, both, pooled, tools):
    tol = 1e-12
    checks = np.stack(
        [
            hits[:, :, 0] - hits[:, :, 1] >= 2,
            both[:, :, 0] - both[:, :, 1] >= 2,
            pooled[:, :, 0] - pooled[:, :, 1] >= 0.01 - tol,
            (tools[:, :, 0] - tools[:, :, 1]).min(-1) >= -0.03 - tol,
            pooled[:, :, 0] >= pooled[:, :, 2:4].max(-1) - tol,
            pooled[:, :, 0] - pooled[:, :, 4] >= 0.03 - tol,
            pooled[:, :, 0] - pooled[:, :, 5:].max(-1) >= 0.01 - tol,
            (tools[:, :, 0] - tools[:, :, 5:].max(2)).min(-1) >= -0.02 - tol,
        ],
        -1,
    )
    return checks, checks[..., :5].all(-1), checks.all(-1)


def report():
    a = io.load(data.DEST, PINS[6304])
    p = io.load(policy.DEST, PINS[6309])
    q = io.load(probe.DEST, PINS[6310])
    b = io.load(policy.scope.previous.train.DEST, PINS[6274])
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
    topic, pairs = key(a)
    guess = q["prediction"]
    correct = np.ones(guess.shape[:-1], bool)
    for f, j in np.ndindex(6, 2):
        code = target[f, j, :, 1]
        same = code[None] == code[:, None]
        rows = a["family"] == f
        correct[:, :, :, rows] &= same[guess[..., j][:, :, :, rows], a["cases"][:, j]]
    law = stream.likelihood(b["test"])
    weights = stream.mix(topic, a["cases"])
    win = np.einsum("msanlhik,nlwik->msanlhw", correct, weights, optimize=True)
    success = np.einsum("msanlhw,ehw->msanle", win, law, optimize=True)
    pooled = success.mean((3, 4, 5))
    tools = np.stack(
        [success[:, :, :, a["family"] == f].mean((3, 4, 5)) for f in range(6)], -1
    )
    np.testing.assert_array_equal(a["cases"][0], [0, 0])
    semantic = p["scores"][..., 0, :] @ law.sum(-1).mean(0)
    right = (semantic < 0) == topic
    hits = right.sum(-1)
    both = right[..., pairs].all(-1).sum(-1)
    checks, passed, distinct = gates(hits, both, pooled, tools)
    return {
        "run": 6311,
        "registration": data.REG,
        "freeze": LOCK,
        "models": policy.NAMES,
        "arms": policy.ARMS,
        "sources": [PINS[k] for k in (6274, 6304, 6309, 6310)],
        "calls": 24,
        "layout": "Semantic score for two forward links weighted over observed histories. Success by model, seed, method, ticket, linkage, world. First five gates for adoption, all for distinct gain.",
    }, {
        "target": target,
        "topic": topic,
        "pairs": pairs,
        "law": law,
        "semantic": semantic,
        "success": success,
        "hits": hits,
        "both": both,
        "pooled": pooled,
        "tools": tools,
        "checks": checks,
        "passed": passed,
        "distinct": distinct,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
