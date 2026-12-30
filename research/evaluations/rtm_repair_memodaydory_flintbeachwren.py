"""A learned history prior controls how many feature interactions reach the next operator."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_valleyirisjay as core
from rtm_repair_memodaydory_valleyirisjay import joint, net, ranked, u

SEEDS = range(209301001, 209301005)


def tags(M):
    return np.column_stack([np.ones(len(M)), 1.0 - 2.0 * joint.c.b.augment(M)])


def history(R, meta, events, prior):
    X, r, y = events
    design = net.design(X)
    signed = 1.0 - 2.0 * meta[r, prior]
    weighted = u.p.context(R)[1][r] * y
    score = (weighted @ design) ** 2 + ((signed * weighted) @ design) ** 2
    support = np.argsort(-score, kind="stable")[:2]
    return int(prior) + 1, support


def prior_mass(old, style):
    tag, indices = old
    if style == "shuffle":
        tag = 1 + tag % 8
        indices = (indices + 1) % 42
    w = np.full(37, 0.5 / 37)
    w[tag] += 0.5
    t = np.full(42, 0.4 / 42)
    t[indices] += 0.3
    q = np.outer(w, t)
    if style == "ignore":
        q.fill(1.0 / q.size)
    return q.ravel()


class Features:
    def __init__(self, R, M, obs, dense=False):
        bits, rows, y = obs
        X = net.design(bits)
        self.tag = tags(M)[rows]
        self.x = X * u.p.context(R)[1][rows, None]
        self.mat = (
            (self.tag[:, :, None] * self.x[:, None, :]).reshape(len(y), -1)
            if dense
            else None
        )
        self.rhs = self.product(y)
        self.diag = self.x[:, 0] @ self.x[:, 0] + 3.0

    def product(self, v):
        if self.mat is not None:
            return v @ self.mat
        return (self.tag.T @ (v[:, None] * self.x)).ravel()

    def col(self, i):
        if self.mat is not None:
            return self.mat[:, i]
        return self.tag[:, i // 42] * self.x[:, i % 42]


def candidates(features, ids, cross):
    D = features.diag
    if not ids:
        return features.rhs, np.full_like(features.rhs, D)
    K = np.asarray(cross)
    G = K[:, ids] + np.eye(len(ids)) * 3.0
    slope = np.linalg.solve(G, features.rhs[ids])
    r = features.rhs - slope @ K
    resid = D - (K * np.linalg.solve(G, K)).sum(0)
    assert resid.min() > 2.9999999
    return r, resid


def fit(features, old, style="memory", audit=None):
    prior = prior_mass(old, style)
    chosen = []
    cross = []
    for stage in range(4):
        r, den = candidates(features, chosen, cross)
        logp = np.log(prior) + 0.5 * np.log(3.0 / den) + r**2 / (1.68 * den)
        logp[chosen] = -np.inf
        best = int(np.flatnonzero(logp >= logp.max() - 1.0e-10)[0])
        if audit is not None:
            audit.append((chosen.copy(), r, den, logp.copy()))
        if style != "four" and logp[best] <= 1.0e-10:
            break
        chosen.append(best)
        cross.append(features.product(features.col(best)))
    ids = np.array(chosen, int)
    if not len(ids):
        return ids, np.zeros(0)
    G = np.asarray(cross)[:, ids] + np.eye(len(ids)) * 3.0
    return ids, np.linalg.solve(G, features.rhs[ids])


def apply(F, M, state):
    idx, coef = state
    if len(idx) == 0:
        return np.zeros(len(M))
    bits = F.reshape(-1, 6)
    z = tags(M)[:, idx // 42] * net.design(bits)[:, idx % 42]
    return np.clip(z @ coef, -1.0, 1.0)


def decode(R, F, M, obs, old, dense=False, style="memory"):
    features = Features(R, M, obs, dense)
    state = fit(features, old, style)
    return apply(F, M, state), state


def trial(seed, k, trained, rate, n=256):
    cache = {}
    baseline = core.independent(trained, rate, seed, k, n, "uniform", cache, False)
    device = core.circuit0
    past = core.past0
    saved = {}

    def probe(s, t, old=False, regime=None):
        out = device(s, t, old, regime)
        if old:
            saved.update(R=out[0], M=out[2])
        return out

    def remember(s, t):
        prior, events = past(s, t)
        saved["old"] = history(saved["R"], saved["M"], events, prior)
        return prior, events

    def choose(s, j, R, F, M, obs, prior):
        small, _, fresh, alt, info = ranked.controller(True)(s, j, R, F, M, obs, prior)
        old = saved["old"]
        z, (ids, coeff) = decode(R, F, M, obs, old)
        direct, (ids0, c0) = decode(R, F, M, obs, old, True)
        np.testing.assert_array_equal(ids, ids0)
        np.testing.assert_allclose(coeff, c0, atol=2.0e-12, rtol=0.0)
        np.testing.assert_allclose(direct, z, atol=2.0e-12, rtol=0.0)
        alt.update(directfit=direct, compact=small)
        for key in ("ignore", "shuffle", "four"):
            alt[key] = decode(R, F, M, obs, old, style=key)[0]
        tags_used = ids // 42
        p = np.bincount(tags_used, weights=abs(coeff), minlength=37)[1:]
        if not p.any():
            p = np.zeros(37)
            p[-1] = 1.0
        info["widths"] = [int(len(ids) == w) for w in range(5)] + [
            len(ids),
            int((tags_used == old[0]).sum()),
            int(np.isin(ids % 42, old[1]).sum()),
            len(ids) * len(M),
            len(M),
        ]
        return z, p, fresh, alt, info

    def extra(target, groups, pred, kw, record):
        np.testing.assert_array_equal(pred["directfit"], pred["protected"])
        record["compare"].extend(
            ["compact", "ignore", "shuffle", "four", "pursuit", "paired"]
        )

    with patch.object(core, "circuit0", probe), patch.object(core, "past0", remember):
        row = core.independent(
            trained,
            rate,
            seed,
            k,
            n,
            "uniform",
            cache,
            True,
            choose=choose,
            extra=extra,
        )
    assert row["scores"]["uniform"][0] == baseline["scores"]["protected"][0]
    return row


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
