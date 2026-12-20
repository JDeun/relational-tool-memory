"""R6345. Score both actual tool outputs after the first probe only."""

import numpy as np
import rtm_repair_follow_score as earlier
import rtm_repair_midpoint_policy as policy

PINS = policy.PINS
io = policy.io
data = policy.data
DEST = policy.file(6345, "score")
LOCK = "7aa6b28f07a6c86c3bfd305e7213458e01bd5c55"
EXTERNAL = (3, 4, 10, 11, 12, 13, 14)


def correct(a, q, v):
    cases = a["cases"]
    result = np.empty((6, 2, 4, 4), bool)
    for f, j, prev, now in np.ndindex(6, 2, 4, 4):
        guess = earlier.probe.old.decode(
            cases[prev], j, q["receipts"][f, j, now, 0], q["book"][f, j]
        )
        y = v["target"][f, np.arange(2), :, 1]
        result[f, j, prev, now] = np.array_equal(
            y[np.arange(2), guess], y[np.arange(2), cases[now]]
        )
    return result


def evaluate(a, v, table, law, choices):
    flip = a["cases"][:, None] != a["cases"][None, :]
    out = []
    for rates in v["rates"]:
        # Average over all four previous settings, both possible winners,
        # and the full distribution of histories. Joint changes may be dependent.
        branch = []
        for w in (0, 1):
            risky = v["topic"][:, None] ^ a["cases"][:, 1 - w]
            mass = earlier.distribution(
                (risky == 0).astype(float)[..., None], flip, rates
            )
            per = np.einsum("njab,ncab->njc", table[a["family"]], mass) / 4
            branch.append(per)
        contribution = np.stack(branch, -1) @ law.T
        rows = np.arange(48)[:, None, None]
        link = np.arange(4)[None, :, None]
        history = np.arange(64)[None, None, :]
        out.append(contribution[rows, choices, link, history].sum(-1).mean(-1))
    return np.stack(out, -1)


def gates(mean, hits, paired):
    x = mean[:, :, 0]
    return np.stack(
        [
            x - mean[:, :, 5] >= 0.005 - 1e-12,
            (hits[:, :, 0] - hits[:, :, 5]).min(-1) >= -1,
            paired[:, :, 0] > paired[:, :, 5],
            x >= mean[:, :, 1:3].max(-1) - 1e-12,
            x - mean[:, :, EXTERNAL].max(-1) >= 0.01 - 1e-12,
        ],
        -1,
    )


def report():
    a = io.load(data.DEST, PINS[6328])
    q = io.load(earlier.probe.DEST, PINS[6338])
    v = io.load(earlier.DEST, PINS[6339])
    p = io.load(policy.DEST, PINS[6344])
    law = io.load(earlier.ex.dev.DEST, PINS[6311])["law"].mean(0)
    table = correct(a, q, v)
    values = evaluate(a, v, table, law, p["choice"])
    mean = values.mean((-1, -2))
    semantic = p["scores"][..., 0, :] @ law.sum(-1)
    hit = (semantic < 0) == v["topic"]
    paired = hit[..., v["pairs"]].all(-1).sum(-1)
    hits = np.stack([hit[..., v["language"] == lang].sum(-1) for lang in range(2)], -1)
    np.testing.assert_equal(paired[:, :, 5:], v["paired"])
    np.testing.assert_equal(hits[:, :, 5:], v["hits"])
    check = gates(mean, hits, paired)
    return {
        "run": 6345,
        "registration": policy.run.REG,
        "freeze": LOCK,
        "arms": policy.ARMS,
        "sources": [PINS[k] for k in (6311, 6328, 6338, 6339, 6344)],
        "layout": "Success by model, seed, arm, report, rate after one actual probe. All four previous settings, linkages and histories integrated. Reused development outcomes. First four checks determine eligibility, fifth checks the external gap.",
    }, {
        "correct": table,
        "value": values,
        "mean": mean,
        "semantic": semantic,
        "paired": paired,
        "hits": hits,
        "check": check,
        "eligible": check[..., :4].all(-1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
