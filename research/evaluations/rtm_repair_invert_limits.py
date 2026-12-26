"""R6183. Passive nonidentifiability and independent recurrence audit."""

import numpy as np
import rtm_repair_invert_check as audit
import rtm_repair_invert_detail as detail

score = detail.score
policy = score.policy
PINS = score.PINS
io = score.io
DEST = policy.data.file(6183, "invert-limits")


def report():
    p, z, s = [
        io.load(m.DEST, PINS[n])
        for n, m in ((6179, policy), (6181, score), (6175, score.source))
    ]
    gaps = np.empty((3, 2, 2, 2, 6))
    tv = []
    blind = []
    for j, pre in enumerate(policy.base.COHORTS):
        w = s[pre + "_weight"] / 3
        normal = w.sum((1, 2))
        reverse = w[:, ::-1].sum((1, 2))
        tv.append(np.abs(normal - reverse).sum() / 2)
        mixture = (w + w[:, ::-1]) / 2
        blind.append(np.max(np.abs(mixture[:, 1].sum(1) / normal - 0.5)))
        for t, n in enumerate(policy.PREFIX):
            for seed, model, arm in np.ndindex(2, 2, 6):
                prob = p[pre + "_prob"][seed, model, arm]
                actual = z["value"][t, j, :, seed, model, arm]
                gaps[t, j, seed, model, arm] = audit.verify(prob, w, actual, n)
    passive = np.array(tv)
    neutral = np.array(blind)
    if np.maximum(passive, neutral).max() > 1e-12:
        raise ValueError("Passive leak")
    return {
        "run": 6183,
        "registration": policy.REG,
        "sources": [PINS[n] for n in (6179, 6181, 6175)],
        "layout": "Total variation of visible distributions, max absolute gap from 1/2 after hiding direction, and independent per-reader validation errors. Full block direction persists, so only the passive prefix is uninformative. No claim of impossibility after feedback.",
    }, {"tv": passive, "neutral": neutral, "gap": gaps}


if __name__ == "__main__":
    io.save(DEST, *report())
