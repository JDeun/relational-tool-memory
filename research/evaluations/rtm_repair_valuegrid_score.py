"""R7232. Compare late fusion with fixed and best direct gains on matched paths."""

import numpy as np
import rtm_repair_gainpair_score as grid
import rtm_repair_latetrust_score as trust
import rtm_repair_stopaudit_score as stop
import rtm_repair_valuegrid_policy as p

src, io, PINS = p.src, p.io, p.PINS
DEST = p.file(7232, "score")
LOCK = "1693d84b6b6fdb9cddecbd08c72c37f76ca4972bee2f0a7242df4596c9ca3270"
COMMIT = "6b60b2115ecc8e07c4af7302045ea017b37c26e0"
FIXED = (2, 1)


def _prefix(prefix, fields):
    return {prefix + key[0].upper() + key[1:]: x for key, x in fields.items()}


def evaluate(index, fixed, policy, mass, passed):
    bank, state = policy["bank"], policy["state"]
    if not np.array_equal(bank, fixed["bank"]):
        raise ValueError("Changed state-specific readers")
    prior = trust.evaluate(bank, state, mass, index, passed)
    active = stop.integrate(policy["calls"], policy["stopState"], bank, mass[1], index)
    stopping = {**active, **stop.compare(active, prior, passed)}
    result = grid.evaluate(
        index,
        fixed,
        policy["grid"],
        state[..., 6, :],
        policy["stopState"][..., 1, :],
        mass[1],
        passed,
    )
    reference = result["mean"][..., len(p.READERS) + p.PAIRS.index(FIXED)]
    return {
        **result,
        "fixed": reference,
        "fixedDelta": result["mean"][..., 46] - reference,
        **_prefix("full", prior),
        **_prefix("stop", stopping),
    }


def report():
    if PINS[7231] != LOCK:
        raise ValueError("Frozen inspection or gain policy changed")
    policy = io.load(p.DEST, LOCK)
    mass = io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"]
    index = io.load(src.DEST, PINS[7225])["index"]
    fixed = io.load(p.panel.DEST, PINS[7228])
    passed = io.load(src.file(7230, "verify"), PINS[7230])["passed"]
    return {
        "run": 7232,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7225, 7228, 7230, 7231)],
        "freeze": LOCK,
        "commit": COMMIT,
        "readers": p.READERS,
        "policies": p.POLICIES,
        "pairs": p.PAIRS,
        "prices": p.PRICE.tolist(),
        "fixedPair": FIXED,
        "conditions": ("clean", "full", "selective"),
        "layout": "Mean accuracy by condition, model and reader. Best and delta include every omission. Fixed uses relation gain 2 and case gain 1. Both requires all three conditions and both physical checks. Full and stop fields retain the original R7208 and R7211 comparisons. Stop budget excludes the 32 common calibration inspections.",
    }, evaluate(index, fixed, policy, mass, passed)


if __name__ == "__main__":
    io.save(DEST, *report())
