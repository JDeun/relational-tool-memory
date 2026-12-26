"""R5984. Precompute responses to either branch of a standard one-bit check."""

import numpy as np
import rtm_clause_decision as d
import rtm_dispatch_witness as old

REG = "c05841269e6b073c8ee7e812ce68f5911ba931d6"
DEST = d.file(5984, "clause-check-plan")
ARMS = (*d.ARMS[:7], "knownRole", "single")


def plan(v):
    previous = d.io.load(old.DEST, d.PINS[5973])
    belief = previous["belief"]
    q = v["q"]
    np.testing.assert_allclose(
        belief, 0.5 + 0.8 * (np.stack([q, 1 - q]) - 0.5), atol=1e-14, rtol=0
    )
    z = v["margins"] * v["scale"][..., None, None]
    sender = np.stack([d.policy.attenuate(z, t) for t in belief], axis=2)
    prob = d.policy.states(sender)
    if prob.shape != (2, 7, 2, 4, 192, 4):
        raise ValueError("Unexpected binding shape")
    return {
        "prob": prob,
        **d.policy.inspect(prob),
        **{
            k: previous[k]
            for k in ("belief", "knownRole", "single", "double", "n", "error")
        },
    }


def report():
    v = d.io.load(d.DEST, d.PINS[5981])
    return {
        "run": 5984,
        "registration": REG,
        "sources": [d.PINS[n] for n in (5973, 5981)],
        "arms": ARMS,
        "models": d.feed.MODELS,
        "axes": "R5973 layout with 192 crossed notices, two standard check branches.",
    }, plan(v)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
