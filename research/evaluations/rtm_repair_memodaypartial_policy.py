"""R9650. Separate the source decision from the choice of correction bank."""

from fractions import Fraction as F
from math import prod

import numpy as np
import rtm_repair_memodaypartial_data as m
from rtm_repair_memodaycausewrite_routes import classify
from rtm_repair_memodayresolve_policy import choose
from rtm_repair_memodaytwincache_exact import _REGIMES, _site


def posterior(counts):
    """One shared replication probability per history, a fresh coin per site."""
    if len(counts) != 5 or min(counts) < 0 or sum(counts) + sum(counts[2:]) != 8:
        raise ValueError("Need eight observations")
    mass = [F(0), F(0)]
    numerators = [F(0)] * 6
    for i, r in enumerate(_REGIMES):
        for rho in (F(0), F(1, 2), F(1)):
            local = [
                [a * (1 - rho) + b * rho for a, b in zip(ind, copy, strict=True)]
                for ind, copy in zip(_site(r, False), _site(r, True), strict=True)
            ]
            weight = prod(sum(t) ** n for n, t in zip(counts, local[1:], strict=True))
            mass[i] += weight
            for j, t in enumerate(local):
                if sum(t):
                    numerators[j] += weight * t[1] / sum(t)
    return [float(x / sum(mass)) for x in (*numerators, mass[1])]


def joint(groups):
    if groups.shape[-1] != 32 or groups.dtype != np.uint8 or groups.max() > 5:
        raise ValueError("Invalid evidence classes")
    counts = np.stack([(groups == k).sum(-1) for k in range(1, 6)], -1)
    distinct, keys = np.unique(counts.reshape(-1, 5), axis=0, return_inverse=True)
    table = np.asarray([posterior(row.tolist()) for row in distinct])
    key = keys.reshape(groups.shape[:-1])
    return table[key[..., None], groups], table[key, 6]


def route(old, site, reply, prob):
    if (
        site.shape != (len(old), 3, 2, 4, 8)
        or prob.shape != (*site.shape[:-1], 32)
        or reply.shape != site.shape
    ):
        raise ValueError("Unaligned DP observations")
    # R9567 expects two replication conditions. Process in two batches and
    # discard the second result. Computation does not pool between histories.
    chunks = [
        choose(old, *(v[:, idx] for v in (site, reply, prob)))
        for idx in ([0, 1], [2, 0])
    ]
    groups = np.concatenate((chunks[0]["groups"], chunks[1]["groups"][:, :1]), axis=1)
    ticks, prior = (
        np.concatenate((chunks[0]["ticks"], chunks[1]["ticks"][:, :, :1]), axis=2)[
            [0, 2]
        ]
        // 4
    )
    cause = classify(groups)
    diverse = (groups == 4).any(-1, keepdims=True)
    bank = np.where(diverse, cause, 2)
    p, regime = joint(groups)
    new = (1 + np.sign(0.5 - p) * old[:, None, None, None, :]).astype(np.uint8)
    paths = np.stack(
        (
            3 * bank + ticks,
            3 * bank + np.where(diverse, ticks, prior),
            3 * cause + ticks,
            6 + prior,
            6 + ticks,
            3 * bank + new,
        )
    )
    site_id = np.arange(32)
    route = paths[0, 0, 1, site_id // 16, 1, site_id]
    return {
        "indices": paths,
        "diverse": diverse[..., 0],
        "p": p,
        "regime": regime,
        "tick": route % 3,
        "cause": route // 3,
        "order": order(),
    }


def order():
    rng = np.random.default_rng(963401)
    return np.stack([rng.permutation(11) for _ in range(32)])


def report():
    bank = m.read(9649)
    result = route(
        bank["old"], *(bank[k][..., 4, :] for k in ("site", "reply", "prob"))
    )
    return m.meta(
        9650,
        [9649],
        "Policy x history x copy condition x twin x phase x site. Index = bank * 3 + source. P is marginal flip probability. Timed plan uses only the first partial stale transcript.",
        arms=m.RULES,
        seed=963401,
    ), result


if __name__ == "__main__":
    m.io.save(m.file(9650, "policy"), *report())
