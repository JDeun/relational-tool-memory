"""Independently train hidden-channel, additive and pooled gates on observed tool replies."""

import json

import numpy as np
import rtm_repair_memodaydory_mapleislejay as agent
from rtm_repair_memodaydory_granitepondtern import fresh, observations
from rtm_repair_memodaydory_mapleislejay import core, gate, u
from rtm_repair_memodaydory_plumvalleyrobin import center

SEEDS = range(211901001, 211901005)
MODES = ("channel", "add", "scalar")


def reverse(z):
    v = z.copy()
    v[:, [2, 3]] = z[:, [3, 2]]
    return v


def erase(z):
    v = np.zeros_like(z)
    v[:, 0] = 1.0
    return v


def describe(R, F, M, obs, state, dense=False):
    old = state["old"]
    b = center(state, old, state["events"], dense)
    h = gate.Features(R, M, obs, dense)
    ids, p = agent.hypotheses(old)
    c, w, _ = agent.posterior(h, old, dense)
    aligned, pick = agent.select(F, M, c)

    def orient(vec):
        beta, bf = agent.solve(h, ids, dense, vec)
        coeff, _, _ = agent.combine(h, ids, p, beta, bf)
        return agent.select(F, M, coeff)[0]

    plus, minus = orient(b), orient(-b)
    stay = agent.select(F, M, agent.posterior(h, old, dense, True)[0])[0]
    recent = gate.apply(F, M, gate.fit(h, old, "ignore"))
    slopes = h.rhs / h.diag
    value = core.normalize(h.rhs * slopes / 1.68)
    single = agent.select(F, M, value * slopes)[0]
    one = np.ones(len(M))
    d = u.p.context(R)[1]
    X = np.column_stack([one, d, recent, single, abs(single), one * value.max()])
    Z = np.column_stack(
        [
            one,
            aligned,
            plus,
            minus,
            stay,
            one * w[:48].max(),
            one * w[48:].sum(),
            one * w[0],
            one * np.linalg.norm(b),
        ]
    )
    return X, Z, pick, w


def init(seed):
    rng = fresh(seed, 35)
    return [rng.normal(0, 0.32, size=shape) for shape in ((6, 8), (9, 8), (8,), (15,))]


def forward(par, X, Z, mode="channel", expand=False):
    W, V, q, r = par
    h = np.tanh(X @ W)
    g = 1 / (1 + np.exp(-(Z @ V)))
    if mode == "add":
        h = np.tanh(X @ W + Z @ V)
    if mode == "scalar":
        g = np.broadcast_to(g.mean(1, keepdims=True), h.shape)
    hidden = h if mode == "add" else h * g
    linear = np.column_stack([X, Z]) @ r
    mix = (hidden * q).sum(1) if expand else hidden @ q
    return np.tanh(linear + mix), h, g


def loss(par, rows, mode):
    X, Z, d, t = rows
    y, h, g = forward(par, X, Z, mode)
    error = d * y - t
    delta = error * d * (1 - y * y) / len(y)
    b = delta[:, None] * par[2]
    if mode == "add":
        dx = dz = b * (1 - h * h)
        dq = h.T @ delta
    else:
        dx = b * g * (1 - h * h)
        dz = b * h
        if mode == "scalar":
            dz = dz.mean(1, keepdims=True)
            g0 = 1 / (1 + np.exp(-(Z @ par[1])))
        else:
            g0 = g
        dz = dz * g0 * (1 - g0)
        dq = (h * g).T @ delta
    return 0.5 * np.mean(error**2), [
        X.T @ dx,
        Z.T @ dz,
        dq,
        np.column_stack([X, Z]).T @ delta,
    ]


def optimize(seed, rows, mode):
    params = init(seed)
    first = [np.zeros_like(w) for w in params]
    second = [np.zeros_like(w) for w in params]
    for j in range(1, 65):
        _, grad = loss(params, rows, mode)
        for x, m, v, g in zip(params, first, second, grad, strict=True):
            g = g + 0.00025 * x
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            x -= 0.02 * (m / (1 - 0.9**j)) / (np.sqrt(v / (1 - 0.999**j)) + 1.0e-8)
    return params


def prior(s, k, device=agent.device):
    R, _, M, _, ask, _ = device(s, k, True)
    events = u.collect(s, R, ask, 768, 6)
    old = gate.history(R, M, events, u.discover(R, M, events))
    return {"R": R, "M": M, "events": events, "old": old}


def development(seed, device=agent.device):
    cases = []
    for off in (40, 44):
        for k in range(8):
            s = seed + off + 100 * k
            state = prior(s, k, device)
            R, F, M, _, ask, _ = device(s, k)
            obs, held, _ = observations(s, R, ask)
            X, Z, _, _ = describe(R, F, M, obs, state)
            idx = fresh(s, 36).choice(np.flatnonzero(held), 64)
            assert not np.isin(idx, obs[1]).any()
            y = ask(F.reshape(-1, 6)[idx], idx)
            cases.append((X[idx], Z[idx], X[idx, 1], y))
    return tuple(np.concatenate(col) for col in zip(*cases, strict=True))


def train(seed, device=agent.device, modes=MODES):
    rows = development(seed, device)
    return {key: optimize(seed, rows, key) for key in modes}


def evaluate(par, data, mode="channel", dense=False):
    X, Z, pick, w = data
    return forward(par, X, Z, mode, dense)[0], pick, w


def stats(par, X, Z):
    y, h, g = forward(par, X, Z)
    masks = [forward(par, X, z)[0] for z in (erase(Z), reverse(Z))]
    _, _, g0 = forward(par, X, erase(Z))
    _, _, g1 = forward(par, X, reverse(Z))
    return [
        len(y),
        g.size,
        int(np.rint(1.0e6 * g.sum())),
        int(np.rint(1.0e6 * np.sum(np.abs(g - g0)))),
        int(np.rint(1.0e6 * np.sum(np.abs(g - g1)))),
        int(np.rint(1.0e6 * np.sum(abs(h * (g - g0))))),
        *[int(np.sum(abs(y - v) > 1.0e-10)) for v in masks],
    ]


def common(state, par, alt, info):
    X, Z, _, _ = state["data"]
    p = par["channel"]
    for key, mode in (("addlate", "add"), ("scalar", "scalar")):
        alt[key] = forward(par[mode], X, Z, mode)[0]
    alt.update(
        noslots=forward(p, X, erase(Z))[0],
        oppslots=forward(p, X, reverse(Z))[0],
        meanonly=forward(p, X, Z, "scalar")[0],
        aligned=Z[:, 1],
    )
    info["neural"] = stats(p, X, Z)


COMMON = ("addlate", "scalar", "noslots", "oppslots", "meanonly", "aligned")


def trial(seed, k, trained, rate, par, n=256):
    def interpret(key, state, R, F, M, obs, dense=False):
        if key == "static":
            return agent.transfer(R, F, M, obs, state["old"], dense, stay=True)
        data = describe(R, F, M, obs, state, dense)
        mode = "add" if key == "addfree" else "channel"
        if key == "active" and not dense:
            state["data"] = data
        if dense:
            for x, v in zip(data[:2], state["data"][:2], strict=True):
                np.testing.assert_allclose(x, v, atol=2.0e-12, rtol=0.0)
        return evaluate(par[mode], data, mode, dense)

    def extend(state, alt, info):
        common(state, par, alt, info)

    def extra(target, groups, pred, kw, record, state):
        record["compare"].extend(COMMON)

    return agent.compare(
        seed,
        k,
        trained,
        rate,
        n,
        controls=("addfree", "fourfree"),
        interpret=interpret,
        extend=extend,
        after=extra,
    )


def batch(s, run=trial, fit=train):
    par = fit(s)
    return core.batch(s, lambda z, k, w, r: run(z, k, w, r, par))


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
