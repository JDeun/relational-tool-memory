"""R6051. Expected remaining margin in the stationary six-hypothesis subproblem."""

import numpy as np
import rtm_trace_retire_score as score

plan = score.plan
feed = score.feed
DEST = feed.data.data.file(6051, "retire-regret")


def reference(keys, counts):
    # Independent likelihood products for each fixed latent relationship.
    # Do not use the current observation in the current prediction.
    rates = np.stack(
        [
            np.where(keys[:, :, j] == bit, 0.09, 0.47)
            for j in range(3)
            for bit in range(2)
        ],
        -1,
    )
    a, b = counts.transpose(2, 0, 1)[..., None]
    likelihood = ((1 - rates) ** a * rates**b + (1 - rates) ** b * rates**a) / 2
    masses = np.cumprod(likelihood, axis=1)
    weights = np.concatenate([np.ones_like(masses[:, :1]), masses[:, :-1]], axis=1)
    weights /= weights.sum(-1, keepdims=True)
    return (weights * 2 * rates * (1 - rates)).sum(-1)


def report():
    v = score.io.load(plan.DEST, score.PINS[6049])
    r = score.io.load(score.DEST, score.PINS[6050])
    q = reference(r["keys"], r["counts"][0])
    np.testing.assert_allclose(v["prob"][0, 13, 0], q, atol=1e-12, rtol=0)
    # Conditional on the realized high-cost opportunities. At least 80
    # failures ensures each shared inspection displaces exactly one repair.
    if np.min(np.isin(r["high"], [1, 2]).sum(-1)) < 80:
        raise ValueError("Need to integrate nonconstant opportunity costs")
    unverified = sum(0.7 * (1 - 0.3**t) for t in range(8))
    sharing = 0.65 + unverified * q
    separate = 8 * 0.30
    opt = np.minimum(sharing, separate)
    np.testing.assert_array_equal(v["choice"][0, 13, 0], sharing < separate)
    # The oracle knows the actual f and is not measurable from prefix data.
    arms = [i for i in range(len(plan.ARMS)) if i != 10]
    gap = np.where(v["choice"][:, arms, 0], sharing, separate) - opt
    paired = gap.sum(-1) / 384
    return {
        "run": 6051,
        "registration": feed.REG,
        "sources": [score.PINS[n] for n in (6049, 6050)],
        "arms": [plan.ARMS[i] for i in arms],
        "layout": "Diagnostics only. Stationary streams with known strength levels, unknown flag and polarity. Conditional decision regret per group, summed per target. Not a bound on empirical gains in another sample.",
    }, {
        "mismatch": q,
        "gap": gap,
        "pair": paired,
        "mean": paired.mean(-1),
        "se": paired.std(-1, ddof=1) / np.sqrt(feed.N),
    }


if __name__ == "__main__":
    score.io.save(DEST, *report())
