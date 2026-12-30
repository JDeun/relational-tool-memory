"""Screen unprofitable actions by an upper bound on the value of information."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_palesprucetern as fusion
import rtm_repair_memodaydory_sunwardwillow as ledger
from rtm_repair_memodaydory_amberstreamfinch import agent, core
from rtm_repair_memodaydory_palesprucetern import aggregate, gate, project

SEEDS = range(217301001, 217301005)


def ceiling(u, a, low, high, d, mate):
    residual = abs((1.0 - a) * low + a * high - u)
    return mate * (
        (1.0 - a) * np.maximum(1.0 - low * (1.0 + d), 0.0)
        + a * np.maximum(1.0 - high * (1.0 + d), 0.0)
        + residual
    )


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
    gain = np.full((len(prospects), len(u)), -1.0)
    for i, (a, low, high) in enumerate(prospects):
        L = low * (1 + m) - 1
        H = high * (1 + m) - 1
        unsafe |= (abs(L) <= eps) | (abs(H) <= eps)
        upper = ceiling(u, a, low, high, d, mate)
        live = free & (upper >= price - eps)
        gain[i, free] = 0.0
        j = np.flatnonzero(live)

        def score(t, j=j):
            x = t[j]
            return (
                1.0
                - x
                + x * p[j]
                + np.where(x * (1.0 + m[j]) > 1.0, x * (d[j] + 1.0) - 1.0, 0.0)
            )

        gain[i, j] = (a[j] * score(high) + (1.0 - a[j]) * score(low) - base[j]) * mate[
            j
        ]
        if stats is not None:
            stats.append(
                [
                    len(u),
                    int(free.sum()),
                    len(j),
                    int((free & ~live).sum()),
                    int((free & (L > 0) & (H > 0)).sum()),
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

        with patch.object(fusion, "local", prune if tape else fusion.local):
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
        for a, b in zip(*tape, strict=True):
            np.testing.assert_array_equal(a, b)
        kw["info"]["transitions"] = ledger.changes(target, groups, pred, tape[1][-1])
        kw["info"]["offer"] = np.sum(stats, axis=0).astype(int).tolist() + [
            len(tape[1][1])
        ]

    with patch.object(core.gate, "observe", watch):
        return agent.compare(
            seed, k, trained, rate, n, controls=("lockedfree",), after=after
        )


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
