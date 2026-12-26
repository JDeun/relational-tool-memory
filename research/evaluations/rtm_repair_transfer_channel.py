"""R6383. Enumerate write channels without using any test sentence or choice."""

import numpy as np
import rtm_repair_cause_balance as balance

io = balance.io
support = balance.support
PINS = support.PINS
REG = "1d1a25f01d3b5e7cdaf310665f219d0945a40baf"
CHANNELS = ("joint", "episode", "relation", "trust80")


def file(n, tag, root=io.ROOT):
    return root / f"rtm-autoresearch-{n}-prefix-repair-transfer-{tag}.json"


DEST = file(6383, "channel")


def reduce_pair(num, den):
    if np.any(den <= 0):
        raise ValueError("Empty posterior")
    g = np.gcd(num, den)
    return np.stack((num // g, den // g), -1)


def score(weight, label):
    return reduce_pair((weight * (1 - 2 * label)).sum(-1), weight.sum(-1))


def subtract(left, right):
    a, b = left.T
    c, d = right.T
    return reduce_pair(a * d - b * c, b * d)


def branches(c, z):
    first, _, bits, episode, k = z["context"].T
    split = support.PAIR[first]
    design = np.stack([0 * split, 1 + 0 * split, split, 1 - split], 1)
    pred = support.rule(design, c["kind"], c["mask"], c["reverse"])
    correct = (pred == ((bits[:, None] >> np.arange(4)) % 2)[..., None]).sum(1)
    prior = np.where(c["kind"] == 0, 3, 2) * 9**correct
    y = z["target"]
    trusted = prior * np.where(episode[:, None] == y, 4, 1)
    sign = 1 - 2 * episode
    alone = reduce_pair(3 * sign * (4**k - 4 ** (4 - k)), 5 * (4**k + 4 ** (4 - k)))
    zero = reduce_pair(0 * sign, np.ones_like(k))
    cases = [np.ones(len(c["kind"]), bool)]
    cases.extend(row == bit for row in c["answers"] for bit in (0, 1))
    rows = []
    for keep in cases:
        relation = score(prior * keep, y)
        joint = score(z["weight"] * keep, y)
        fixed = score(trusted * keep, y)
        rows.append(
            np.stack(
                [
                    np.column_stack([subtract(joint, relation), relation]),
                    np.column_stack([alone, zero]),
                    np.column_stack([zero, relation]),
                    np.column_stack([subtract(fixed, relation), relation]),
                ]
            )
        )
    raw = np.stack(rows, 1)
    unique, ix = np.unique(raw.reshape(-1, 4), axis=0, return_inverse=True)
    ids = ix.reshape(raw.shape[:-1])
    np.testing.assert_array_equal(unique[ids], raw)
    return unique, ids


def report():
    c = io.load(support.DEST, PINS[6376])
    z = io.load(balance.mixed.DEST, PINS[6378])
    frac, ix = branches(c, z)
    parts = frac[:, ::2] / frac[:, 1::2]
    if abs(parts.sum(1)).max() > 1 + 1e-12:
        raise ValueError("Orientation out of bounds")
    return {
        "run": 6383,
        "registration": REG,
        "arms": CHANNELS,
        "sources": [PINS[k] for k in (6376, 6378)],
        "layout": "Reduced numerator and denominator pairs for episode increment and relation. Index by arm, branch and public context. Branch 0 skips the experiment. Others are 1 + 2*action + response, without averaging either responses or logits.",
    }, {"fraction": frac, "part": parts, "index": ix}


if __name__ == "__main__":
    io.save(DEST, *report())
