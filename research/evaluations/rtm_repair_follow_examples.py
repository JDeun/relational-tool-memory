"""R6334. Simulate completed historical audits. Expose no current test replies."""

import numpy as np
import rtm_repair_follow_policy as policy
import rtm_repair_offset_score as dev

data = policy.data
io = data.io
PINS = policy.PINS
DEST = data.file(6334, "examples")
SEEDS = (632802, 632803)
TEST = 632804
RATES = np.array(
    [[0.5, 0.125, 0.0625], [0.5, 0.125, 0.125], [0.7, 0.22, 0.022], [0.7, 0.22, 0.209]]
)


def draws(rng, n, law):
    # Each row is one request. Settings and channel mappings are independent.
    return np.stack(
        [
            rng.integers(48, size=(n, 4)),
            rng.integers(4, size=(n, 4)),
            rng.choice(64, size=(n, 4), p=law.sum(-1)),
            rng.integers(4, size=(n, 4)),
        ],
        -1,
    )


def audits(u, rates):
    high, low, joint = rates.T[:, :, None]
    if ((joint < 0) | (joint > np.minimum(high, low)) | (high + low - joint > 1)).any():
        raise ValueError("Impossible paired distribution")
    return (u < high + low - joint).astype(np.int8) + (u < joint).astype(np.int8)


def development(seed, law, topic, cases):
    rng = np.random.default_rng(seed)
    n = 1024
    rows = draws(rng, n, law)
    r, c, h, _ = rows.transpose(2, 0, 1)
    winner = (rng.random(h.shape) < (law[:, 1] / law.sum(-1))[h]).astype(int)
    risky = topic[r] ^ cases[c, 1 - winner]
    weak = rng.choice([0.08, 0.16], n)
    rates = np.stack(
        [rng.choice([0.4, 0.6], n), weak, weak * rng.choice([0.1, 0.9], n)], -1
    )
    previous = audits(rng.random((n, 32)), rates)
    high, low, joint = rates.T[:, :, None]
    u = rng.random(h.shape)
    a = u < high
    b = (u < joint) | ((u >= high) & (u < high + low - joint))
    flipped = np.stack([np.where(risky == 0, a, b), np.where(risky == 1, a, b)], -1)
    return {
        "rows": rows,
        "audits": previous,
        "flipped": flipped,
        "rates": rates,
        "winner": winner,
    }


def test(law):
    rng = np.random.default_rng(TEST)
    rows = draws(rng, 256, law)
    u = rng.random((256, 32))
    records = np.stack([audits(u, np.tile(r, (256, 1))) for r in RATES])
    # Random order within the flattened stream. A model receives each row
    # independently and is never given the permutation or environment.
    return {
        "testRows": rows,
        "testAudits": records,
        "permutation": rng.permutation(4 * 256 * 4 * 2),
    }


def report():
    z = io.load(dev.DEST, PINS[6311])
    a = io.load(dev.data.DEST, PINS[6304])
    b = io.load(data.DEST, PINS[6328])
    np.testing.assert_array_equal(a["cases"], b["cases"])
    law = z["law"].mean(0)
    train = [development(seed, law, z["topic"], a["cases"]) for seed in SEEDS]
    return {
        "run": 6334,
        "registration": data.REG,
        "sources": [PINS[k] for k in (6304, 6311, 6328)],
        "seeds": SEEDS,
        "testSeed": TEST,
        "layout": "Rows are ticket, linkage, six-observation history, previous setting. Each audit is the number of changed operations in a simulated completed pair. Training has both actual changes, test has only past counts. Identical groups and common uniform draws across test conditions.",
    }, {**{k: np.stack([p[k] for p in train]) for k in train[0]}, **test(law)}


if __name__ == "__main__":
    io.save(DEST, *report())
