"""Estimate residual benefit before touching the specialist inputs."""

import json

import numpy as np
import rtm_repair_memodaydory_amberstreamfinch as net
import rtm_repair_memodaydory_sprucebayfinch as experts
from rtm_repair_memodaydory_amberstreamfinch import agent, core, gate, u

SEEDS = range(213901001, 213901005)
COMMON = (
    "aligned",
    "fixedexpert",
    "devicewide",
    "sparserow",
    "noslots",
    "oppslots",
    "norecent",
    "noevents",
    "fullroute",
)


def cheap(d, b, w):
    x, y, z = w
    return np.column_stack([np.ones(len(d)), d, b, abs(b), d * abs(b), x, y, z])


def features(X, Z):
    return cheap(X[:, 1], Z[:, 1], Z[:, 5:8].T)


def train(seed):
    rows = net.development(seed)
    params = experts.optimize(seed, tuple(t[:512] for t in rows))
    X, Z, d, y = [r[512:] for r in rows]
    H = features(X, Z)
    prediction = experts.expand(params, experts.design(X, Z))[2]
    error = 0.5 * (prediction * d[:, None] - y[:, None]) ** 2
    risk = error[:, :1] - error[:, 1:]
    beta = np.linalg.solve(H.T @ H + 3.0 * np.eye(8), H.T @ risk)
    return [*params, beta, risk.mean(0)]


def select(model, H, mode):
    if mode == "fixed":
        return np.full(len(H), 1 + np.argmax(np.round(model[5], 12)))
    score = H @ model[4]
    if mode == "device":
        score = np.broadcast_to(score.mean(0), score.shape)
    return np.argmax(
        np.round(np.column_stack([np.zeros(len(H)), score - 0.0003]), 12), axis=1
    )


def run_expert(model, X, Z, ids):
    f = experts.design(X, Z)
    z = Z[:, 1].copy()
    for j in range(2):
        row = np.flatnonzero(ids == j + 1)
        if len(row):
            v = model[1][:, 3 * j : 3 * j + 3]
            delta = np.tanh(np.tanh(f[row] @ v) @ model[2][j] + model[3][j])
            z[row] += (1 - abs(z[row])) * delta
    return z


def full(model, X, Z, mode="row"):
    ids = select(model, features(X, Z), mode)
    values = experts.expand(model[:4], experts.design(X, Z))[2]
    return values[np.arange(len(X)), ids], ids


def early(model, R, F, M, obs, state, mode="row"):
    old = state["old"]
    h = gate.Features(R, M, obs)
    c, w, _ = agent.posterior(h, old)
    z, pick = agent.select(F, M, c)
    d = u.p.context(R)[1]
    one = np.ones(len(z))
    W = np.array([w[:48].max(), w[48:].sum(), w[0]])
    H = cheap(d, z, W[:, None] * one)
    chosen = select(model, H, mode)
    row = np.flatnonzero(chosen)
    if len(row):
        b = net.center(state, old, state["events"])
        ids, p = agent.hypotheses(old)
        P = F.reshape(-1, 6)[row]
        T = M[row]

        def orient(vec):
            beta, bf = agent.solve(h, ids, False, vec)
            coeff, _, _ = agent.combine(h, ids, p, beta, bf)
            return agent.select(P, T, coeff)[0]

        plus, minus = orient(b), orient(-b)
        stay = agent.select(P, T, agent.posterior(h, old, False, True)[0])[0]
        recent = gate.apply(P, T, gate.fit(h, old, "ignore"))
        slopes = h.rhs / h.diag
        value = core.normalize(h.rhs * slopes / 1.68)
        single = agent.select(P, T, value * slopes)[0]
        a = one[row]
        X = np.column_stack([a, d[row], recent, single, abs(single), a * value.max()])
        Z = np.column_stack(
            [a, z[row], plus, minus, stay, H[row, 5:], a * np.linalg.norm(b)]
        )
        z[row] = run_expert(model, X, Z, chosen[row])
    return z, pick, w, chosen


def common(state, model, alt, info):
    X, Z = state["data"][:2]
    y, j = full(model, X, Z)
    np.testing.assert_allclose(y, state["z"], rtol=0.0, atol=2.0e-12)
    np.testing.assert_array_equal(j, state["selected"])
    x = X.copy()
    x[:, 2:] = 0
    events = Z.copy()
    events[:, [2, 3, 8]] = 0
    alt.update(
        aligned=Z[:, 1],
        fixedexpert=full(model, X, Z, "fixed")[0],
        devicewide=full(model, X, Z, "device")[0],
        sparserow=experts.route(model[:4], X, Z)[0],
        noslots=full(model, X, net.erase(Z))[0],
        oppslots=full(model, X, net.reverse(Z))[0],
        norecent=full(model, x, Z)[0],
        noevents=full(model, X, events)[0],
        fullroute=y,
    )
    n = np.bincount(j, minlength=3)
    f = select(model, features(X, Z), "fixed")
    v = select(model, features(X, Z), "device")
    info["early"] = [
        *n.tolist(),
        int(np.sum(n > 0) > 1),
        int(np.sum(n[1:] > 0) > 1),
        int(not j.any()),
        int(np.sum(j != f)),
        int(np.sum(j != v)),
        int(np.sum(abs(y - Z[:, 1]) > 1.0e-10)),
        int(f[0]),
        int(v[0]),
    ]


def trial(seed, k, trained, rate, model, n=256):
    def interpret(key, state, R, F, M, obs, dense=False):
        if key == "static":
            return agent.transfer(R, F, M, obs, state["old"], dense, stay=True)
        mode = {"fixedfree": "fixed", "devicefree": "device"}.get(key, "row")
        if dense:
            data = net.describe(R, F, M, obs, state, True)
            state["data"] = data
            return full(model, *data[:2], mode)[0], *data[2:]
        z, pick, w, j = early(model, R, F, M, obs, state, mode)
        if key == "active":
            state["selected"] = j
        return z, pick, w

    def extend(state, alt, info):
        common(state, model, alt, info)

    def extra(target, groups, pred, kw, record, state):
        record["compare"].extend(COMMON)
        np.testing.assert_array_equal(pred["protected"], pred["fullroute"])

    return agent.compare(
        seed,
        k,
        trained,
        rate,
        n,
        controls=("fixedfree", "devicefree"),
        interpret=interpret,
        extend=extend,
        after=extra,
    )


def study(seeds):
    return [net.batch(s, trial, train) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
