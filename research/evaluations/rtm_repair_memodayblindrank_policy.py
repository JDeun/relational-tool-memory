"""R9432. Compare propagation rules with the same eight observed sites."""

from math import lcm

import numpy as np
import rtm_repair_memodayblindrank_data as m
from rtm_repair_memodaycompact_kernel import compile_new
from rtm_repair_memodaycompact_measure import groups
from rtm_repair_memodayprobeagain_measure import rank as shortlist

UNIT = lcm(16, *[8 * (33 - length) for length in range(4, 33, 4)])


def catalog():
    rows = [np.zeros(32, bool)]
    masses = [UNIT]
    pos = np.arange(32)
    for length in range(4, 33, 4):
        count = 33 - length
        for start in range(count):
            rows.append((pos >= start) & (pos < start + length))
            masses.append(UNIT // (8 * count))
    for word in range(16):
        rows.append((word & (1 << (pos // 8))) != 0)
        masses.append(UNIT // 16)
    return np.stack(rows), np.array(masses, np.int64)


RULES, MASS = catalog()


def nearest(n, d):
    q, r = np.divmod(n, d)
    return q + ((2 * r > d) | ((2 * r == d) & (q % 2 == 1)))


def mixture(old, rank, sites, changed):
    # Work in exact units of UNIT/8^8. Independent sites contribute 4^8
    # to marginal likelihood, and preserve the observed bit with mass 7/8.
    rules = RULES[:, np.argsort(rank)]
    matches = (changed[..., None, :] == rules[:, sites]).sum(-1)
    weights = (7**matches) * MASS
    iid = UNIT * (4**8)
    local = np.full((*changed.shape[:-1], 32), 4, np.int64)
    local[..., sites] = 1 + 6 * changed
    numerator = 8 * (weights @ rules) + local * iid
    denominator = weights.sum(-1, keepdims=True) + iid
    flip = nearest(numerator, denominator)
    return np.where(old > 0, 8 - flip, flip)


def decide(old, now, rank, sites, masks, replies):
    changed = replies != old[sites]
    keep = np.broadcast_to(old, (*replies.shape[:-1], 32))
    override = keep.copy()
    override[..., sites] = replies
    group = np.argsort(rank) // 8
    majority = keep.copy()
    for k in range(4):
        select = group[sites] == k
        decision = 2 * changed[..., select].sum(-1) > select.sum()
        majority[..., group == k] *= np.where(decision[..., None], -1, 1).astype(
            old.dtype
        )
    majority[..., sites] = replies
    packed = compile_new(old, now, sites, masks, use_set=True)
    code = changed @ (1 << np.arange(8))
    fixed = np.unpackbits(packed[code], axis=-1, bitorder="little")
    return np.stack(
        [
            4 + 4 * keep,
            np.full_like(keep, 4),
            4 + 4 * override,
            4 + 4 * majority,
            8 * fixed,
            mixture(old, rank, sites, changed),
        ],
        axis=-2,
    ).astype(np.uint8)


def report():
    bank = m.read(9430)
    observed = m.read(9431)["observed"]
    out = np.empty((128, 7, 4, 4, 6, 32), np.uint8)
    for i in range(128):
        _, old, now = shortlist(bank["totals"][i], bank["tie"][i])
        masks = groups(bank["episodes"][i])
        for j, sites in enumerate(bank["sample"][i]):
            out[i, :, j] = decide(
                old, now, bank["rank"][i], sites, masks, observed[i, :, j]
            )
    return {
        "run": 9432,
        "registration": m.REG,
        "sources": [m.PINS[9430], m.PINS[9431]],
        "arms": m.ARMS,
        "layout": "Posterior left weight in eighths by history, world, sample, phase, arm and site. Tie to nearest even, no labels during allocation.",
    }, {"tick": out}


if __name__ == "__main__":
    m.io.save(m.file(9432, "policy"), *report())
