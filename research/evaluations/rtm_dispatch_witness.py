"""R5973. Condition on a single independent binary reference check per group."""

import numpy as np
import rtm_dispatch_mirror as mirror

d = mirror.d
p = d.policy
DEST = d.file(5973, "witness-plan")
N = np.array([1, 8, 32])
ERROR = np.array([0.0, 0.1, 0.25, 0.5, 0.9])
ARMS = (*p.ARMS[:7], "knownRole")


def plan(v):
    q = v["q"]
    if not np.array_equal(q, p.Q):
        raise ValueError("Wrong history")
    # Witness 0: sender is B, interpreted as aligned. Witness 1: sender A.
    belief = 0.5 + 0.8 * (np.stack([q, 1 - q]) - 0.5)
    scaled = v["margins"] * v["scale"][..., None, None]
    result = []
    for t in belief:
        result.append(p.attenuate(scaled, t))
    sender = np.stack(result, axis=2)
    prob = p.states(sender)
    if prob.shape != (2, 7, 2, 4, 104, 4):
        raise ValueError("Wrong adapter responses")
    choices = p.inspect(prob)
    # Freeze BOTH role hypotheses before retrieving the held-out order.
    oracle = p.inspect(p.states(np.stack([belief, 1 - belief], axis=-1)))
    bound = d.io.load(mirror.DEST, d.PINS[5972])
    two = np.array([[0, 1], [2, 0]])
    return {
        **choices,
        "prob": prob,
        "belief": belief,
        "knownRole": oracle["decisions"],
        "single": bound["winner"],
        "double": two,
        "n": N,
        "error": ERROR,
    }


def report():
    v = d.io.load(d.DEST, d.PINS[5966])
    return {
        "run": 5973,
        "registration": mirror.REG,
        "sources": [d.PINS[n] for n in (5966, 5972)],
        "models": d.feed.MODELS,
        "arms": ARMS,
        "axes": "decisions=model,arm,witness bit,history,notice,family,triple. knownRole=bit,history,announced side,family,triple. double=sender version,receiver version gives repair.",
    }, plan(v)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
