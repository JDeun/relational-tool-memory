"""R6299. Score inspection and both halves of minimal scope changes after freezing."""

import numpy as np
import rtm_repair_center_score as previous
import rtm_repair_scope_policy as policy

io = policy.io
data = policy.data
PINS = policy.PINS
DEST = data.file(6299, "score")
LOCK = "f5387e65700a12852e074eb6af9c31b60f73dec1"


def join(a):
    pairs = np.asarray(data.fresh.PAIRS)
    lookup = {
        data.prompts(f + 6, pairs[f, k, t])[0][0]: (f, k, t)
        for f, k, t in np.ndindex(6, 4, 2)
    }
    prompts = a["current"][48:, 0, 0]
    if len(lookup) != 48 or set(prompts) != set(lookup):
        raise ValueError("Mismatched prompts")
    family, pair, topic = np.array([lookup[s] for s in prompts]).T
    np.testing.assert_array_equal(family, a["family"][48:] - 6)
    order = np.argsort((4 * family + pair) * 2 + topic)
    np.testing.assert_array_equal(topic[order], np.tile([0, 1], 24))
    return family, topic, order.reshape(24, 2)


def gates(hits, paired, pooled, tools):
    tol = 1e-12
    checks = np.stack(
        [
            hits[:, :, 0] >= hits[:, :, 1] + 2,
            paired[:, :, 0] >= paired[:, :, 1] + 2,
            pooled[:, :, 0] >= pooled[:, :, 1] + 0.01 - tol,
            np.all(tools[:, :, 0] >= tools[:, :, 1] - 0.03 - tol, axis=-1),
            pooled[:, :, 0] >= pooled[:, :, 2] - tol,
            pooled[:, :, 0] >= pooled[:, :, 3] + 0.03 - tol,
            pooled[:, :, 0] >= pooled[:, :, 4:].max(2) + 0.01 - tol,
            np.all(tools[:, :, 0] >= tools[:, :, 4:].max(2) - 0.02 - tol, axis=-1),
        ],
        axis=-1,
    )
    return checks, checks[..., :5].all(-1), checks.all(-1)


def report():
    a = io.load(data.DEST, PINS[6293])
    x = io.load(policy.DEST, PINS[6298])
    past = io.load(previous.DEST, PINS[6290])
    family, topic, pairs = join(a)
    correct = (x["semantic"] < 0) == topic
    hits = correct.sum(-1)
    parts = correct[..., pairs].sum(-1)
    paired = (parts == 2).sum(-1)
    weights = previous.policy.cal.second.mix(topic, past["cases"])
    chosen = past["valid"][family[:, None, None], x["choice"]]
    branch = np.einsum("msanlhik,nlwik->msanlhw", chosen, weights, optimize=True)
    success = np.einsum("msanlhw,ehw->msanle", branch, past["law"], optimize=True)
    pooled = success.mean((3, 4, 5))
    tools = np.stack(
        [success[:, :, :, family == f].mean((3, 4, 5)) for f in range(6)], -1
    )
    checks, passed, distinct = gates(hits, paired, pooled, tools)
    return {
        "run": 6299,
        "registration": data.REG,
        "freeze": LOCK,
        "models": policy.NAMES,
        "arms": policy.ARMS,
        "sources": [PINS[n] for n in (6290, 6293, 6298)],
        "layout": "Scores and counts by model, seed, method. Success keeps notice, linkage and world. Pairs are ordered by family and template and contain indices of the topic-0 and topic-1 halves. First five checks for adoption, all eight for unique advantage.",
    }, {
        "family": family,
        "topic": topic,
        "pairs": pairs,
        "hits": hits,
        "paired": paired,
        "perPair": parts,
        "success": success,
        "pooled": pooled,
        "tools": tools,
        "checks": checks,
        "passed": passed,
        "distinct": distinct,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
