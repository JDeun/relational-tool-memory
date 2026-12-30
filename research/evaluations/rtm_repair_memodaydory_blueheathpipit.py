"""Learn the history weight from variation in held-row response gains."""

import json

import numpy as np
import rtm_repair_memodaydory_copperridgeauk as sample
from rtm_repair_memodaydory_amberstreamfinch import agent, gate, u

SEEDS = range(220901001, 220901005)
BASE = ("fourfree", "alignfree", "ignorefree", "poolfree")
ALT = ("aligned", "pool", "half", "fliptrust", "minfold", "novar")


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


def features(lo, p, stats):
    a, b, c, d = [stats[i] / 1.0e6 for i in (2, 3, 6, 7)]

    def gain(t, x, y):
        return 2 * t * x - t * t * y

    def optimum(x, y):
        return gain(np.clip(x / y, 0.0, 1.0) if y > 1.0e-10 else 0.0, x, y)

    loss = optimum(a, b) + optimum(c, d) - optimum(a + c, b + d)
    assert loss >= -1.0e-9
    return np.array([1.0, p, lo, min(b, d), b + d, max(0.0, loss)])


def train(seed):
    pieces = []
    for off in (40, 44):
        for k in range(8):
            s = seed + off + 100 * k
            prior = sample.net.prior(s, k)["old"]
            R, F, M, _, ask, _ = agent.device(s, k)
            obs, held, _ = sample.net.observations(s, R, ask)
            v = features(*cross(R, M, obs, prior))
            f = gate.decode(R, F, M, obs, prior, False, "ignore")[0]
            h = agent.transfer(R, F, M, obs, prior)[0]
            j = sample.sample(s, F, obs, held)
            d = u.p.context(R)[1][j]
            y = ask(F.reshape(-1, 6)[j], j)
            pieces.append(((d * (h[j] - f[j]))[:, None] * v, y - d * f[j]))
    X, y = (np.concatenate(g) for g in zip(*pieces, strict=True))

    def fit(H):
        return np.linalg.solve(H.T @ H + np.eye(H.shape[1]), H.T @ y)

    return fit(X), fit(X[:, :-1])


def evaluate(R, F, M, obs, old, model, dense=False):
    lo, p, stats = cross(R, M, obs, old, dense)
    X = features(lo, p, stats)
    w = float(np.clip(X @ model[0], 0.0, 1.0))
    nv = float(np.clip(X[:-1] @ model[1], 0.0, 1.0))
    stats[-1] = round(w * (2 * (stats[2] + stats[6]) - w * (stats[3] + stats[7])))
    stats.extend([round(1.0e6 * nv), round(1.0e6 * X[-1]), round(1.0e6 * lo)])
    h, choice, wt = agent.transfer(R, F, M, obs, old, dense)
    f, local = gate.decode(R, F, M, obs, old, dense, "ignore")
    z = f if w == 0 else h if w == 1 else (1.0 - w) * f + w * h
    return z, choice if w else local, wt, (f, h, w, p, stats, nv, lo)


def trial(s, k, t, r, model, n=256):
    def interpret(key, state, R, F, M, obs, dense=False):
        old = state["old"]
        if key in ("alignfree", "static"):
            return agent.transfer(R, F, M, obs, old, dense, stay=key == "static")
        if key == "ignorefree":
            return *gate.decode(R, F, M, obs, old, dense, "ignore"), None
        z, ids, wt, data = evaluate(R, F, M, obs, old, model, dense)
        f, h, w, p, stats, _, _ = data
        if key == "poolfree":
            return f + p * (h - f), ids, wt
        if not dense:
            state["data"] = data
        else:
            assert state["data"][4] == stats
            np.testing.assert_allclose(z, f + w * (h - f), rtol=0, atol=1e-12)
        return z, ids, wt

    def extend(state, alt, info):
        f, h, w, p, stats, nv, v = state["data"]
        R, F, M, obs, old = (state[q] for q in ("R1", "F1", "M1", "obs", "old"))

        perm = np.arange(len(M)).reshape(2, -1)[:, ::-1].ravel()
        x, rows, y = obs
        z, *_ = evaluate(
            R[:, ::-1], F.reshape(-1, 6)[perm], M[perm], (x, perm[rows], y), old, model
        )
        np.testing.assert_allclose(z[perm], state["z"], atol=2e-12, rtol=0.0)
        np.testing.assert_array_equal(f, alt["ignore"])
        alt.update(
            aligned=h,
            pool=f + p * (h - f),
            half=(h + f) * 0.5,
            fliptrust=h + w * (f - h),
            minfold=f + v * (h - f),
            novar=f + nv * (h - f),
        )
        info["trustfold"] = stats[:9] + [
            int(w == 0),
            int(0 < w < 1),
            int(w == 1),
            round(1e6 * w),
            round(1e6 * p),
            round(1e6 * v),
            int(np.sum(abs(h - f) > 1e-10)),
            int(np.sum(abs(state["z"] - f) > 1e-10)),
        ]
        info["additional"] = stats[9:]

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
    return [sample.net.batch(s, trial, train) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
