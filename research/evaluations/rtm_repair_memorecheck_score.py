"""R7442. Exact allocation with one recheck across four independent API pairs."""

import numpy as np
import rtm_repair_memorecheck_policy as p

io, PINS = p.io, p.PINS
LOCK = "7c752e6e31d1af8e2c74ea7fb201dc6464e8c7441b070a16ef6da9bdab069bca"
COMMIT = "88fd8a414ce152c748ae806f248474d5f3c3c28e"
DEST = p.file(7442, "score")


def probabilities(env):
    # Eight states per pair, indexed by true key and the two corruption bits.
    truth, x, y = np.indices((2, 2, 2)).reshape(3, -1)
    factors = np.where(
        np.array([x, y])[None, :, :], env[:, :, None], 1 - env[:, :, None]
    )
    return truth, x, y, 0.5 * factors.prod(1)


def weights(sim):
    # Layout: assignment, position in quartet, choice rule.
    lo = sim == sim.min(1, keepdims=True)
    hi = sim == sim.max(1, keepdims=True)
    return np.stack(
        [
            lo / lo.sum(1, keepdims=True),
            np.full(sim.shape, 0.25),
            hi / hi.sum(1, keepdims=True),
        ],
        axis=2,
    )


def score_group(z, g, events, law):
    t, x, y = events
    a, b = t ^ x, t ^ y
    item = np.asarray(g)[None, :]
    sim = z["sim"][item, a, b]
    w = weights(sim)
    if not np.allclose(law.sum(1), 1, rtol=0, atol=1e-12):
        raise ValueError("Not a probability distribution")
    hit = law @ np.einsum("ekr,ek->er", w, x)
    # Average the languages inside each event. Only the selected past response changes.
    read = z["read"].mean(2).transpose(1, 2, 3, 0, 4)
    ignore = z["ignore"].mean(2).transpose(1, 2, 0, 3)
    sign = (1 - 2 * t)[..., None, None]
    keep = (1 + sign * read[item, a, b]) / 2
    corrected = (1 + sign * read[item, t, b]) / 2
    drop = (1 + sign * ignore[item, b]) / 2
    increment = np.einsum("ekr,ekmc->emcr", w, corrected - keep) / 4
    all_rates = np.concatenate(
        [
            keep.mean(1)[..., None] + increment,
            keep.mean(1)[..., None],
            drop.mean(1)[..., None],
        ],
        axis=-1,
    )
    return hit, np.einsum("de,emcr->dmcr", law, all_rates)


def judge(hit, rate, bars, passed):
    difference = rate[:, :, :, 0, 0] - rate[:, :, :, 0, 1]
    group = difference.mean(0)
    omitted = (group.sum(0) - group) / 7
    return (
        passed
        & ((hit[..., 0] - hit[..., 1]).mean() >= bars[0] - 1e-12)
        & (group.mean(0) >= bars[1] - 1e-12)
        & (difference.mean(1).min(0) >= -bars[2] - 1e-12)
        & (omitted.min(0) > 1e-12)
    )


def evaluate(z):
    if not np.array_equal(z["groups"], np.arange(32).reshape(4, 8).T):
        raise ValueError("Changed four-item groups")
    t, x, y, mass = probabilities(z["env"])
    states = np.indices((8,) * 4).reshape(4, -1).T
    law = mass[:, states].prod(-1)
    events = [v[states] for v in (t, x, y)]
    results = [score_group(z, g, events, law) for g in z["groups"]]
    hit, rate = [np.stack(parts, axis=1) for parts in zip(*results, strict=True)]
    half = (rate[..., :3] + rate[..., 3, None]) / 2
    return {
        "hit": hit,
        "rate": rate,
        "half": half,
        "valid": judge(hit, rate, z["bars"], z["passed"]),
    }


def report():
    if PINS[7441] != LOCK:
        raise ValueError("Changed rankings or predictions")
    return {
        "run": 7442,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Exact expected hit per recheck and accuracy over all four requests. Axes env,group,[model,method],action. Low,uniform,high cosine,keep,ignore old. Half repeats the old response with probability 0.5.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
