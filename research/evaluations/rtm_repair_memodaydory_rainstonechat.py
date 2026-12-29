"""Update the role of historical grouping with a larger hypothesis dictionary."""

import json
from itertools import combinations

import numpy as np
import rtm_repair_memodaydory_dewbrookwren as u
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(202701001, 202701005)
TRIPLES = np.array(list(combinations(range(6), 3)))


def design(bits, extended=True):
    base = u.p.design(bits)
    if not extended:
        return base
    x = 1.0 - 2.0 * bits
    return np.column_stack([base, x[:, TRIPLES].prod(2)])


def fit(R, attr, obs, prior, extended=True):
    bits, row, y = obs
    gap = u.p.context(R)[1][row]
    x = design(bits, extended)
    tags = (1.0 - 2.0 * attr[row]).T
    signed = (gap * y) @ x
    contrasts = tags @ ((gap * y)[:, None] * x)
    mass = gap @ gap
    bias = tags @ (gap**2)
    score = np.max(np.square(contrasts), axis=1) / (2.0 * (0.84 * mass + 1.0))
    if prior is not None:
        score[prior] += np.log(7.0)
    prob = np.exp(score - score.max())
    prob /= prob.sum()
    raw = np.stack([signed + contrasts, signed - contrasts], 1)
    den = np.column_stack([mass + bias, mass - bias]) + 6.0
    levels = raw / den[:, :, None]
    keep = np.argpartition(-abs(levels), 1, axis=2)[:, :, :2]
    chosen = np.zeros_like(levels)
    np.put_along_axis(chosen, keep, np.take_along_axis(levels, keep, axis=2), axis=2)
    # Each name routes through the appropriate side of each source hypothesis.
    gates = chosen[np.arange(len(prob))[:, None], attr.T.astype(int)]
    return np.einsum("g,gri->ri", prob, gates), prob


def apply(F, gate, extended=True):
    return np.clip((gate * design(F.reshape(-1, 6), extended)).sum(1), -1.0, 1.0)


def prepare(seed, k, history):
    prior, _ = u.past(seed, k)
    R, F, meta, law, ask, audit = u.circuit(seed, k)
    obs = u.collect(seed, R, ask)
    fresh = u.discover(R, meta, obs)
    gate, prob = fit(R, meta, obs, prior)
    z = apply(F, gate)
    orig = u.predict(F, u.fit(R, meta, obs, prior))
    base = apply(F, fit(R, meta, obs, prior, False)[0], False)
    flat = apply(F, fit(R, meta, obs, None)[0])
    pack, info, check = u.bundle(
        R,
        F,
        law,
        history,
        z,
        (orig, base, flat),
        lambda: audit(z, prior, int(prob.argmax()), fresh),
    )
    info["belief"] = [
        int(prob[prior] >= 0.75),
        int(prob[prior] <= 0.25),
        int(prob.argmax() != prior),
        int(np.rint(prob[prior] * 1e6)),
    ]
    return pack, info, check


def trial(seed, k, trained, n=256):
    return u.p.i.study_one(seed, k, trained, n, prepare, 0.45)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
