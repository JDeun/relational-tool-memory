"""R6390. Vary reliability within every mechanism while holding the inspection fixed."""

from math import comb

import numpy as np
import rtm_repair_transfer_score as score

io = score.io
PINS = score.PINS
DEST = score.channel.file(6390, "trust")


def split(z):
    # Posterior responsibilities of the two source types. The observed episode
    # is a fifth Bernoulli trial conditional on the true target orientation.
    ctx = z["context"]
    k = ctx[:, 4]
    count = k[:, None] + (z["target"] == ctx[:, 3, None])
    relative = np.stack([4 ** (5 - count), 4**count])
    denom = relative.sum(0)
    if np.any(z["weight"] % denom):
        raise ArithmeticError("Nonintegral split")
    w = relative * (z["weight"] // denom)
    np.testing.assert_array_equal(w.sum(0), z["weight"])
    for i, r in enumerate((0.2, 0.8)):
        observed = np.bincount(k, weights=w[i].sum(-1)) / w[i].sum()
        expected = [comb(4, j) * r**j * (1 - r) ** (4 - j) for j in range(5)]
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-13)
    return w


def report():
    c, z, b, v, _, _ = score.inputs()
    prev = io.load(score.DEST, PINS[6388])
    w = split(z)
    if w[0].sum() != w[1].sum():
        raise ValueError("Source prior")
    count = z["context"][:, 4]
    results = []
    mass = []
    for weights in w:
        rates = []
        row = []
        for k in range(5):
            part = weights * (count[:, None] == k)
            rates.append(score.aggregate(c, z, b, v, part, prev["payoff"]))
            row.append(part.sum() / weights.sum())
        results.append(np.stack(rates, axis=3))
        mass.append(row)
    by_count = np.stack(results, 3)
    conditional = np.einsum("msarjhk,rj->msarhk", by_count, np.array(mass))
    np.testing.assert_allclose(
        conditional.mean(3), prev["rate"][:, :, :, 0], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        by_count[:, :, 0, :, 2], by_count[:, :, 10, :, 2], rtol=0, atol=1e-12
    )
    return {
        "run": 6390,
        "registration": score.channel.REG,
        "sources": [PINS[i] for i in (6376, 6378, 6380, 6383, 6384, 6387, 6388)],
        "arms": score.policy.ARMS,
        "layout": "Scores by model, seed, reader, true source reliability 20/80 percent, audit successes 0 through 4, policy and mechanism. Conditional omits the count axis. The same audit-informed action is shared for all readers, including fixed trust. Skip never uses an intervention.",
    }, {"byCount": by_count, "conditional": conditional, "mass": np.array(mass)}


if __name__ == "__main__":
    io.save(DEST, *report())
