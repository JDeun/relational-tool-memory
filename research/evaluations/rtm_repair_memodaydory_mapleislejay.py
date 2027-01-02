"""Test how inferred correspondences change downstream calls at a fixed width."""

import json
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_granitepondtern import (
    acquire,
    confidence,
    core,
    gate,
    normal,
    ranked,
    u,
    widths,
)
from rtm_repair_memodaydory_hazelcliffswift import hypotheses, offsets

SEEDS = range(210901001, 210901005)


def scenario(seed, k):
    return (2 * (seed - 1) + k + k // 4) % 4


def mapping(s, t):
    group, feature = np.random.SeedSequence(s + 31000).spawn(34)[32:]
    r = scenario(s, t)
    a = (
        int(np.random.default_rng(group).integers(1, 8))
        if r == 2 or (r == 1 and t < 4)
        else 0
    )
    b = (
        int(np.random.default_rng(feature).integers(1, 6))
        if r == 2 or (r == 1 and t >= 4)
        else 0
    )
    return a, b


def device(s, t, old=False, regime=None):
    if old:
        z = s + 30 if scenario(s, t) == 3 else s
        return normal(z, t, True, regime)
    R, F, M, law, ask, audit = normal(s, t, False, regime)
    a, b = mapping(s, t)
    display = np.roll(F, b, axis=-1)
    tags = np.roll(M, a, axis=-1)

    def query(x, r):
        return ask(np.roll(x, -b, axis=-1), r)

    def grade(z, prior, chosen, fresh):
        def back(j):
            return (j - a) % 8 if 0 <= j < 8 else j

        return audit(z, prior, back(chosen), back(fresh))

    return R, display, tags, law, query, grade


H = np.array([[1, s, t, s * t] for t in (-1.0, 1.0) for s in (-1.0, 1.0)])


def diagonal(h, ids):
    base = ids[:6, :2]
    t = h.tag[:, ids[::6, 2] // 42]
    cross = h.x[:, base[:, 0]] * h.x[:, base[:, 1]]
    d = np.empty((8, 6, 4))
    d[:, :, 0] = h.diag
    d[:, :, 1] = cross.sum(0)
    d[:, :, 2] = (t.T @ h.x[:, 0] ** 2)[:, None]
    d[:, :, 3] = t.T @ cross
    e = d.reshape(-1, 4) @ H.T
    assert e.min() > 2.99999999
    return e


def solve(h, ids, dense=False, center=None):
    rhs = h.rhs[ids]
    if center is not None:
        rhs = rhs + 3 * center
    if dense:
        X = h.mat[:, ids].transpose(1, 0, 2)
        G = X.transpose(0, 2, 1) @ X + 3 * np.eye(4)
        beta = np.linalg.solve(G, rhs[..., None])[..., 0]
        logdet = np.linalg.slogdet(G)[1] - 4 * np.log(3.0)
    else:
        e = diagonal(h, ids)
        beta = ((rhs @ H.T) / e) @ H / 4
        logdet = np.log(e / 3).sum(1)
    cost = 0.0 if center is None else 3 * np.sum(center**2, axis=-1)
    return beta, ((rhs * beta).sum(1) - cost) / 1.68 - 0.5 * logdet


def posterior(h, old, dense=False, stay=False):
    ids, p = hypotheses(old)
    if stay:
        p.fill(0.0)
        p[0] = 0.8
    beta, bf = solve(h, ids, dense)
    return combine(h, ids, p, beta, bf)


def combine(h, ids, p, beta, bf):
    single = h.rhs / h.diag
    score = h.rhs * single / 1.68 + 0.5 * np.log(3.0 / h.diag)
    raw = np.r_[
        np.log(np.maximum(p, 1.0e-300)) + bf,
        np.log(0.1),
        np.log(0.1 / len(score)) + score,
    ]
    raw[: len(p)][p == 0.0] = -np.inf
    wt = core.normalize(raw)
    c = wt[len(p) + 1 :] * single
    np.add.at(c, ids, wt[: len(p), None] * beta)
    return c, wt, beta


def select(F, M, c):
    idx = np.lexsort((np.arange(len(c)), -np.round(abs(c), 10)))[:4]
    chosen = idx, c[idx]
    return gate.apply(F, M, chosen), chosen


def transfer(R, F, M, obs, old, dense=False, *, stay=False):
    h = gate.Features(R, M, obs, dense)
    c, w, _b = posterior(h, old, dense, stay)
    return *select(F, M, c), w


def mark(row, seed, k, w):
    r = scenario(seed, k)
    a, b = mapping(seed, k)
    ids = (offsets[:, 0] != 0).astype(int) + 2 * (offsets[:, 1] != 0)
    masses = np.r_[np.bincount(ids, weights=w[:48], minlength=4), w[48:].sum()]
    q = np.r_[w[:48], w[48:].sum()]
    j = 6 * a + b if r != 3 else 48
    row["info"]["movement"] = (
        [int(r == i) for i in range(4)]
        + [round(1.0e6 * x) for x in masses]
        + [round(1.0e6 * q[j]), int(j == q.argmax()), int(w[48:].sum() >= 0.5)]
    )
    return row


def compare(
    seed,
    k,
    trained,
    rate,
    n,
    *,
    environment=device,
    controls=("staticfree", "fourfree"),
    interpret=None,
    extend=None,
    after=None,
    observe=None,
    augment=None,
):
    cache = {}
    state = {}
    past = core.past0

    def probe(s, t, old=False, regime=None):
        obj = environment(s, t, old, regime)
        if old:
            state.update(R=obj[0], M=obj[2])
        return obj

    def remember(s, t):
        prior, events = past(s, t)
        state["events"] = events
        state["old"] = gate.history(state["R"], state["M"], events, prior)
        if augment is not None:
            augment(state)
        return prior, events

    def fit(key, R, F, M, obs, dense=False):
        if interpret is not None:
            return interpret(key, state, R, F, M, obs, dense)
        return transfer(
            R, F, M, obs, state["old"], dense, stay=key in ("staticfree", "static")
        )

    def query(s, R, F, M, ask, prior, key):
        if observe is not None:
            return observe(state, s, R, F, M, ask, prior, key)
        return acquire(s, R, F, M, ask, prior, key)

    def fixed(style):
        def choose(s, j, R, F, M, obs, prior):
            if style == "fourfree":
                z, (ids, c) = gate.decode(R, F, M, obs, state["old"], style="four")
            else:
                z, (ids, c), _ = fit(style, R, F, M, obs)
            return z, confidence(ids, c), u.discover(R, M, obs), {}, {}

        return choose

    def main(s, j, R, F, M, obs, prior):
        small, _, fresh, alt, info = ranked.controller(True)(s, j, R, F, M, obs, prior)
        old = state["old"]
        z, (ids, c), w = fit("active", R, F, M, obs)
        direct, (idx, b), w1 = fit("active", R, F, M, obs, True)
        state["w"] = w
        np.testing.assert_allclose(w1, w, atol=2.0e-12, rtol=0.0)
        np.testing.assert_array_equal(ids, idx)
        np.testing.assert_allclose(c, b, atol=2.0e-12, rtol=0.0)
        np.testing.assert_allclose(direct, z, atol=2.0e-12, rtol=0.0)
        alt.update(
            directfit=direct, compact=small, static=fit("static", R, F, M, obs)[0]
        )
        for key in ("ignore", "shuffle", "four"):
            alt[key] = gate.decode(R, F, M, obs, old, style=key)[0]
        info["widths"] = widths(ids, old, M)
        state.update(R1=R, F1=F, M1=M, obs=obs, z=z, ids=ids, coef=c)
        if extend is not None:
            extend(state, alt, info)
        return z, confidence(ids, c), fresh, alt, info

    def extra(target, groups, pred, kw, record):
        np.testing.assert_array_equal(pred["directfit"], pred["protected"])
        for key in controls:
            same = kw["info"]["vs" + key][:2]
            assert same == [384, 384] if observe is None else min(same) >= 288
        record["compare"].extend(
            ["compact", "ignore", "shuffle", "four", "pursuit", "paired", "static"]
        )
        if after is not None:
            after(target, groups, pred, kw, record, state)

    with patch.object(core, "circuit0", probe), patch.object(core, "past0", remember):
        base = {}
        for key in controls:
            choose = fixed(key)
            base[key] = core.independent(
                trained, rate, seed, k, n, key, cache, False, query, choose
            )
        row = core.independent(
            trained, rate, seed, k, n, "active", cache, True, query, main, extra
        )
        for key in controls:
            assert row["scores"][key][0] == base[key]["scores"]["protected"][0]
    return mark(row, seed, k, state["w"])


def trial(seed, k, trained, rate, n=256):
    return compare(seed, k, trained, rate, n)


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
