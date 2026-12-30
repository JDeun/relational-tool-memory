"""Compute exact binary action values from the public-side branch."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_alderstonechat as screen
import rtm_repair_memodaydory_palesprucetern as fusion
import rtm_repair_memodaydory_sunwardwillow as ledger
from rtm_repair_memodaydory_amberstreamfinch import agent, core
from rtm_repair_memodaydory_palesprucetern import aggregate, gate, project

SEEDS = range(218301001, 218301005)


def branch(u, a, x, y, p, d, m):
    low = np.minimum(x, y)
    w = np.where(x <= y, 1.0 - a, a)
    correction = np.where(low * (1.0 + m) <= 1.0, 1.0 - low * (1.0 + d), 0.0)
    return w * correction + (p + d) * ((1.0 - a) * x + a * y - u)


def local(v, op, wt, S, refs, prospects, price, eps, stats=None):
    u = v.u
    pub = gate.g.public(v)
    z = aggregate(v, op, wt, S.shape[1])
    p, d, label, lead = project(z, S, pub)
    m = d.copy()
    unsafe = np.zeros(len(u), bool)
    for T in refs:
        margin = project(z, T, pub, False)
        unsafe |= abs(u * (1.0 + margin) - 1.0) <= eps
        m = np.minimum(m, margin)

    def value(b):
        threshold = b * (1.0 + m) - 1.0
        unsafe[:] |= abs(threshold) <= eps
        return 1.0 - b + b * p + np.where(threshold > 0, b * (d + 1.0) - 1.0, 0.0)

    base = value(u)
    mate = base[np.arange(len(base)) ^ 1]
    free = u * (m + 1.0) > 1.0
    chosen = np.where(free, label, pub)
    gap = np.where(free, np.minimum(u * lead, u * (d + 1.0) - 1.0), 1.0)
    unsafe |= (gap * mate <= eps) | (base * mate <= eps)
    gain = np.empty((len(prospects), len(u)))
    for i, (a, low, high) in enumerate(prospects):
        L = low * (1.0 + m) - 1.0
        H = high * (1.0 + m) - 1.0
        both = free & (L <= 0) & (H <= 0)
        unsafe |= (abs(L) <= eps) | (abs(H) <= eps) | both
        gain[i] = branch(u, a, low, high, p, d, m) * mate
        if stats is not None:
            gold = (a * value(high) + (1.0 - a) * value(low) - base) * mate
            ok = free & ~both
            np.testing.assert_allclose(gain[i, ok], gold[ok], atol=2e-12, rtol=0)
            cross = ok & ((L <= 0) | (H <= 0))
            stats.append(
                [
                    len(u),
                    int(free.sum()),
                    int(cross.sum()),
                    int(both.sum()),
                    int((cross & (gold < -1e-12)).sum()),
                    int((cross & (gold > price)).sum()),
                    int((ok & (high < low)).sum()),
                ]
            )
    gain[:, ~free] = -1.0
    flat = (
        gain.T.reshape(len(u) // 2, 2, -1).transpose(0, 2, 1).reshape(len(u) // 2, -1)
    )
    top = flat.argmax(1)
    i = np.arange(len(top))
    best = flat[i, top]
    flat[i, top] = -np.inf
    trouble = (
        unsafe.reshape(-1, 2).any(1)
        | (abs(best - price) <= eps)
        | ((best >= price) & (best - flat.max(1) <= eps))
    )
    return chosen, top, best - price, trouble


def trial(seed, k, trained, rate, n=256):
    old = core.gate.observe
    tape = []
    stats = []

    def watch(x, kind, req, v, op, wt, views, *args, **kw):
        def prune(*a):
            return local(*a, stats=stats)

        with patch.object(
            fusion, "local", [fusion.local, screen.local, prune][len(tape)]
        ):
            out = old(x, kind, req, v, op, wt, views, *args, **kw)
        versions = []
        for version in views:
            _, _, table, refs = version[0]
            ans, lock = core.gate.model.e.constrained(
                v._replace(u=out[0]), op, table, refs, wt, False
            )
            versions.extend([ans, lock])
        tape.append((out[0], *out[3:], *versions, core.gate.g.public(v)))
        return out

    def after(target, groups, pred, kw, record, state):
        np.testing.assert_array_equal(pred["lockedfree"], pred["protected"])
        np.testing.assert_array_equal(pred["screenfree"], pred["protected"])
        for a, b, c in zip(*tape, strict=True):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(a, c)
        kw["info"]["transitions"] = ledger.changes(target, groups, pred, tape[1][-1])
        kw["info"]["offer"] = np.sum(stats, axis=0).astype(int).tolist() + [
            len(tape[1][1])
        ]

    with patch.object(core.gate, "observe", watch):
        return agent.compare(
            seed,
            k,
            trained,
            rate,
            n,
            controls=("lockedfree", "screenfree"),
            after=after,
        )


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
