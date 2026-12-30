"""Keep the context pairing between immediate and downstream confirmation returns."""

import json

import numpy as np
import rtm_repair_memodaydory_amberfirthrail as e
from rtm_repair_memodaydory_amberfirthrail import ARMS, GRID, a, f, g, u

SEEDS = range(261101001, 261101013)


def pack_table(pack):
    ch = pack[1].reshape(-1, 2, 2)
    bank, inv = np.unique(ch, axis=0, return_inverse=True)
    assert np.array_equal(ch, bank[inv.ravel()])
    return pack, bank, inv.reshape(2, -1)


def product(d, delta):
    # Average the positive part over independently paired context indices.
    n = d.shape[-1]
    out = []
    for diff, shift in zip(d, delta, strict=True):
        order = np.sort(diff)
        ps = np.r_[0.0, np.cumsum(order)]
        i = np.searchsorted(order, -shift)
        out.append((ps[-1] - ps[i] + (n - i) * shift).mean() / n)
    return np.array(out)


def continuation(r, q, cfg, independent):
    pack, bank, inv = cfg
    slots = bank.reshape(-1, 2)
    w = (r @ slots.T)[:, None, :]
    top = q @ slots.T
    score = (
        (w * np.interp(top / w, GRID, pack[0])).reshape(len(r), 2, len(bank), 2).sum(-1)
    )
    cells = e.immediate(r, pack)
    left = score[:, :, inv[0]].max(1)
    add = score[:, :, inv[1]] - left[:, None]
    gap = cells[:, 1] - cells[:, 0]
    bonus = (
        product(gap, add)
        if independent
        else np.maximum(gap[:, None] + add, 0).mean((1, 2))
    )
    return (cells[:, 0] + left).mean(1) + bonus


def fit(seed):
    counts, data, widths = e.fit(seed)
    return counts, {k: pack_table(v) for k, v in data.items()}, widths


def choose(st, signs, cfg, tabs, bits, pool, method):
    note = {
        "live": 0,
        "raw": 0,
        "unique": 0,
        "switched": 0,
        "cell": 0,
        "delta": 0,
        "lost": 0,
    }
    if method not in ("memory", "analytic"):
        return e.choose(st, signs, cfg[0], tabs, bits, pool, method)
    if len(signs) >= 22:
        return e.choose(st, signs, cfg[0], tabs, bits, pool, "memory")[0], note
    p = u.mode(st)
    base = g.value(tabs, p, pool)
    mass = tabs.sum(-1) @ p
    states = e.step1(st, signs, tabs, bits)
    r = states.sum((1, 2, 3))
    q = e.joint(states, signs, bits, False)

    def calc(separate):
        val = continuation(r, q, cfg, separate)
        return base + (val.reshape(3, 2) * mass).sum(1)

    if method == "analytic":
        return f.rank(calc(True)), {}
    linked = calc(False)
    i = f.rank(linked)
    # Diagnostics on exactly the same history. The next action was already chosen.
    alt = calc(True)
    j = f.rank(alt)
    note.update(
        live=1,
        raw=cfg[2].size,
        unique=len(cfg[1]),
        switched=int(i != j),
        cell=int((i == 2) != (j == 2)),
        delta=round(1e9 * (linked.max() - alt.max())),
        lost=round(1e9 * (linked.max() - linked[j])),
    )
    return i, note


def batch(seed):
    params = fit(seed)
    return [e.compare(seed, k, *params, ARMS, choose) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
