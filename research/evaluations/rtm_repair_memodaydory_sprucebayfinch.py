"""Choose one small learned residual or bypass computation on an aligned row."""

import json

import numpy as np
import rtm_repair_memodaydory_amberstreamfinch as net
from rtm_repair_memodaydory_amberstreamfinch import agent

SEEDS = range(212901001, 212901005)
LAMBDA = 0.0003
MODES = ("sparse", "add", "channel")
COMMON = (
    "aligned",
    "mixture",
    "addlate",
    "channel",
    "noslots",
    "oppslots",
    "always",
    "current",
)


def init(seed):
    gen = net.fresh(seed, 39)
    return [gen.normal(0, 0.20, shape) for shape in ((15, 3), (15, 6), (2, 3), (2,))]


def design(X, Z):
    return np.column_stack([X, Z])


def probabilities(f, w):
    l = f @ w
    a = np.exp(l - l.max(1, keepdims=True))
    return a / a.sum(1, keepdims=True)


def expand(par, f):
    _W, V, q, r = par
    h = np.tanh(f @ V).reshape(-1, 2, 3)
    out = np.tanh((h * q).sum(2) + r)
    b = f[:, 7:8]
    y = b + (1 - abs(b)) * np.column_stack([np.zeros(len(h)), out])
    return h, out, y


def loss(par, rows):
    X, Z, d, t = rows
    f = design(X, Z)
    p = probabilities(f, par[0])
    h, out, y = expand(par, f)
    e = y * d[:, None] - t[:, None]
    costs = e * e / 2
    costs[:, 1:] += LAMBDA
    value = (p * costs).sum(1, keepdims=True)
    dl = p * (costs - value) / len(p)
    dv = (p * e)[:, 1:] * d[:, None] * (1 - abs(Z[:, 1:2])) * (1 - out**2) / len(p)
    dh = dv[:, :, None] * par[2] * (1 - h * h)
    return value.mean(), [
        f.T @ dl,
        f.T @ dh.reshape(-1, 6),
        (h * dv[:, :, None]).sum(0),
        dv.sum(0),
    ]


def optimize(seed, rows):
    params = init(seed)
    first = [np.zeros_like(w) for w in params]
    second = [np.zeros_like(w) for w in params]
    for j in range(1, 65):
        _, grad = loss(params, rows)
        for x, m, v, g in zip(params, first, second, grad, strict=True):
            g = g + 0.00025 * x
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            x -= 0.02 * (m / (1 - 0.9**j)) / (np.sqrt(v / (1 - 0.999**j)) + 1.0e-8)
    return params


def train(seed, modes=MODES):
    rows = net.development(seed)
    return {
        kind: (
            optimize(seed, rows) if kind == "sparse" else net.optimize(seed, rows, kind)
        )
        for kind in modes
    }


def route(par, X, Z, mode="sparse"):
    f = design(X, Z)
    p = probabilities(f, par[0])
    ids = np.argmax(np.round(p, 12), axis=1)
    if mode == "always":
        ids = 1 + np.argmax(p[:, 1:], axis=1)
    if mode in ("dense", "mixture"):
        y = expand(par, f)[2]
        if mode == "mixture":
            return (p * y).sum(1), ids, 2 * len(X)
        return y[np.arange(len(y)), ids], ids, 2 * len(X)
    y = Z[:, 1].copy()
    work = 0
    for j in range(2):
        ix = np.flatnonzero(ids == j + 1)
        if len(ix):
            w = par[1][:, 3 * j : 3 * j + 3]
            z = np.tanh(np.tanh(f[ix] @ w) @ par[2][j] + par[3][j])
            y[ix] += (1 - abs(y[ix])) * z
            work += len(ix)
    return y, ids, work


def apply(par, data, kind):
    X, Z = data[:2]
    if kind == "aligned":
        return Z[:, 1]
    if kind in ("channel", "add"):
        return net.forward(par[kind], X, Z, kind)[0]
    return route(par["sparse"], X, Z, kind)[0]


def common(state, par, alt, info):
    data = state["data"]
    X, Z = data[:2]
    p = par["sparse"]
    y, ids, n = route(p, X, Z)
    ref, idx, N = route(p, X, Z, "dense")
    np.testing.assert_array_equal(ids, idx)
    np.testing.assert_allclose(y, ref, rtol=0.0, atol=2.0e-12)
    assert n == np.count_nonzero(ids)
    alt.update(
        aligned=Z[:, 1],
        current=X[:, 2],
        mixture=apply(par, data, "mixture"),
        always=apply(par, data, "always"),
        addlate=apply(par, data, "add"),
        channel=apply(par, data, "channel"),
        noslots=route(p, X, net.erase(Z))[0],
        oppslots=route(p, X, net.reverse(Z))[0],
    )
    info["sparse"] = [
        *np.bincount(ids, minlength=3).tolist(),
        n,
        N,
        int(np.sum(abs(y - Z[:, 1]) > 1e-10)),
        int(np.sum(abs(y - alt["mixture"]) > 1e-10)),
        int(np.sum(abs(y - alt["always"]) > 1e-10)),
    ]


def trial(seed, k, trained, rate, par, n=256):
    def interpret(key, state, R, F, M, obs, dense=False):
        if key == "static":
            return agent.transfer(R, F, M, obs, state["old"], dense, stay=True)
        data = net.describe(R, F, M, obs, state, dense)
        if key == "active" and not dense:
            state["data"] = data
        kind = {"alignedfree": "aligned", "mixfree": "mixture"}.get(
            key, "dense" if dense else "sparse"
        )
        return apply(par, data, kind), *data[2:]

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
        controls=("alignedfree", "mixfree"),
        interpret=interpret,
        extend=extend,
        after=extra,
    )


def study(seeds):
    return [net.batch(s, trial, train) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
