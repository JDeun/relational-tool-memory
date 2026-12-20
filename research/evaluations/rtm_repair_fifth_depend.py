"""R6321. Hold both marginal change rates fixed and vary simultaneous changes."""

from math import comb

import numpy as np
import rtm_repair_fifth_score as score

io = score.io
policy = score.policy
PINS = score.PINS
REG = "3ab3c3a5687c8ae6ade57e15875c1d53aeea785b"
DEST = policy.file(6321, "depend")
JOINT = np.array([0.0, 1 / 16, 25 / 256, 1 / 8])
ESTIMATE = np.minimum((np.arange(33) + 1) / 48, 1 / 8)
RULES = ("random", "uncertain", "unchanged", "fixed", "knownRate", "audited")


def posterior(p, q):
    if not 0 <= q <= 0.125 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid simultaneous rate or initial probability")
    a = 0.125 + 0.375 * p
    return np.stack([(0.625 - a - q) / (1 - a), q / a], -1)


def countlaw(rate):
    return np.array([comb(32, k) * rate**k * (1 - rate) ** (32 - k) for k in range(33)])


def report():
    x = io.load(policy.DEST, PINS[6316])
    z = io.load(score.world.DEST, PINS[6317])
    r = io.load(score.DEST, PINS[6318])
    weight = np.stack([countlaw(q) for q in JOINT])
    np.testing.assert_allclose(weight.sum(1), 1, rtol=0, atol=1e-12)
    output = np.zeros((2, 2, 4, 6, 3))
    by_count = np.zeros((2, 2, 4, 33, 3))
    for i, j in np.ndindex(2, 2):
        choice = x["choice"][i, j, 0]
        confidence = x["confidence"][i, j, 0]
        mass, base_loss, _ = score.states(z, choice)
        ordinary = score.rules(x, i, j, 0)[:3]
        for e in range(3):
            prob = mass[e]
            # The first reply distribution is fixed by the marginals.
            # Change only the conditional loss within each observed state.
            prior = prob.sum(-1)
            error = (prob * base_loss[e]).sum(-1)
            first = 1 - error.sum()
            risk = {
                q: prob * score.inclusion(posterior(confidence, q), prob)
                for q in np.unique(np.r_[ESTIMATE, JOINT])
            }
            basic = np.stack([prob * score.inclusion(rank, prob) for rank in ordinary])
            for n, q in enumerate(JOINT):
                losses = np.stack([error - prior * q, prior * q], -1) / prob
                if losses.min() < -1e-12 or losses.max() > 1 + 1e-12:
                    raise ValueError("Infeasible coupling")
                if n == 1:
                    np.testing.assert_allclose(losses, base_loss[e], rtol=0, atol=1e-12)
                dest = output[i, j, n, :, e]
                dest[:3] = first + (basic * losses).sum((1, 2, 3, 4))
                dest[3] = first + (risk[1 / 16] * losses).sum()
                dest[4] = first + (risk[q] * losses).sum()
                counts = by_count[i, j, n, :, e]
                counts[:] = [
                    first + (risk[estimate] * losses).sum() for estimate in ESTIMATE
                ]
                dest[5] = counts @ weight[n]
    np.testing.assert_allclose(
        output[:, :, 1, :4], r["rates"][:, :, 0][:, :, [0, 1, 2, 4]], atol=1e-11, rtol=0
    )
    return {
        "run": 6321,
        "registration": REG,
        "sources": [PINS[i] for i in (6316, 6317, 6318)],
        "rules": RULES,
        "layout": "Model, seed, simultaneous change probability, priority rule, environment. By-count substitutes the number of observed simultaneous changes in 32 prior complete audits for rule.",
    }, {
        "joint": JOINT,
        "estimate": ESTIMATE,
        "weight": weight,
        "rates": output,
        "byCount": by_count,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
