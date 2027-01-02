"""Switch relational inputs by signed gains on disjoint validation rows."""

import json

import numpy as np
from rtm_repair_memodaydory_amberstreamfinch import agent, core, gate, u

SEEDS = range(219901001, 219901005)
BASE = ("fourfree", "alignfree", "ignorefree", "poolfree")
ALT = ("aligned", "pool", "half", "fliptrust", "ungrouped")


def partition(r):
    _, start, rev = np.unique(r, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(start))[rev] % 2


def limit(a, b):
    return float(
        np.min(
            np.clip(
                np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 1.0e-10),
                0.0,
                1.0,
            )
        )
    )


def guard(y, f, h, r, side):
    a = (h - f) * (y - f)
    b = (h - f) ** 2
    stats = []
    limits = []
    for k in range(2):
        i = side == k
        _, inv = np.unique(r[i], return_inverse=True)
        A, B = a[i].sum(), b[i].sum()
        c, d = (np.bincount(inv, weights=t[i]) for t in (a, b))
        limits.append(limit(np.r_[A, A - c], np.r_[B, B - d]))
        stats.extend([int(i.sum()), len(c), round(1e6 * A), round(1e6 * B)])
    w = round(min(limits), 11)
    pooled = round(limit(a.sum(), b.sum()), 11)
    gain = np.sum((y - f) ** 2 - (y - (f + w * (h - f))) ** 2)
    assert abs(gain - w * (2 * a.sum() - w * b.sum())) < 1e-8 and gain >= -1e-8
    return w, pooled, stats + [round(1e6 * gain)]


def cross(R, M, obs, old, dense=False, group=True):
    x, r, y = obs
    side = partition(r) if group else np.arange(len(r)) % 2
    if group:
        assert not np.intersect1d(r[side == 0], r[side == 1]).size
    f = np.empty(len(r))
    h = np.empty(len(r))
    scale = u.p.context(R)[1][r]
    for k in range(2):
        mask = side == k
        H = gate.Features(R, M, tuple(v[~mask] for v in obs), dense)
        c, _, _ = agent.posterior(H, old, dense)
        h[mask] = agent.select(x[mask], M[r[mask]], c)[0] * scale[mask]
        f[mask] = (
            gate.apply(x[mask], M[r[mask]], gate.fit(H, old, "ignore")) * scale[mask]
        )
    return guard(y, f, h, r, side)


def evaluate(R, F, M, obs, old, dense=False):
    w, p, stats = cross(R, M, obs, old, dense)
    h, choice, wt = agent.transfer(R, F, M, obs, old, dense)
    f, local = gate.decode(R, F, M, obs, old, dense, "ignore")
    z = f if w == 0 else h if w == 1 else (1.0 - w) * f + w * h
    return z, choice if w else local, wt, (f, h, w, p, stats)


def trial(s, k, t, r, n=256):
    def interpret(key, state, R, F, M, obs, dense=False):
        old = state["old"]
        if key in ("alignfree", "static"):
            return agent.transfer(R, F, M, obs, old, dense, stay=key == "static")
        if key == "ignorefree":
            return *gate.decode(R, F, M, obs, old, dense, "ignore"), None
        z, ids, wt, data = evaluate(R, F, M, obs, old, dense)
        f, h, w, p, stats = data
        if key == "poolfree":
            return f + p * (h - f), ids, wt
        if not dense:
            state["data"] = data
        else:
            assert state["data"][4] == stats
            np.testing.assert_allclose(z, f + w * (h - f), rtol=0, atol=1e-12)
        return z, ids, wt

    def extend(state, alt, info):
        f, h, w, p, stats = state["data"]
        R, F, M, obs, old = (state[q] for q in ("R1", "F1", "M1", "obs", "old"))
        v = cross(R, M, obs, old, group=False)[0]
        perm = np.arange(len(M)).reshape(2, -1)[:, ::-1].ravel()
        x, rows, y = obs
        z, *_ = evaluate(
            R[:, ::-1], F.reshape(-1, 6)[perm], M[perm], (x, perm[rows], y), old
        )
        np.testing.assert_allclose(z[perm], state["z"], atol=2e-12, rtol=0.0)
        np.testing.assert_array_equal(f, alt["ignore"])
        alt.update(
            aligned=h,
            pool=f + p * (h - f),
            half=(h + f) * 0.5,
            fliptrust=h + w * (f - h),
            ungrouped=f + v * (h - f),
        )
        info["trustfold"] = stats + [
            int(w == 0),
            int(0 < w < 1),
            int(w == 1),
            round(1e6 * w),
            round(1e6 * p),
            round(1e6 * v),
            int(np.sum(abs(h - f) > 1e-10)),
            int(np.sum(abs(state["z"] - f) > 1e-10)),
        ]

    def after(target, groups, pred, kw, record, state):
        record["compare"].extend(ALT)
        change = (pred["four"] != pred["protected"]).reshape(-1, 2).any(1)
        agree = (pred["ignore"] == pred["aligned"]).reshape(-1, 2).all(1)

        def correct(key):
            return (pred[key] == target).reshape(-1, 2).all(1)

        pre, post = correct("four"), correct("protected")
        kw["info"]["changedpairs"] = [
            int(x.sum())
            for flag in (agree, ~agree)
            for x in (flag, flag & change, flag & ~pre & post, flag & pre & ~post)
        ]

    return agent.compare(
        s, k, t, r, n, controls=BASE, interpret=interpret, extend=extend, after=after
    )


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
