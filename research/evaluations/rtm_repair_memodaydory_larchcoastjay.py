"""Learn a device policy on actual paired development outcomes."""

import json

import numpy as np
import rtm_repair_memodaydory_maplecreektern as prev
from rtm_repair_memodaydory_maplecreektern import (
    agent,
    cheap,
    core,
    experts,
    features,
    gate,
    net,
    run_expert,
    u,
)

SEEDS = range(215901001, 215901005)
OPTIONS = ("rowpolicy", "firstexpert", "secondexpert")
COMMON = prev.COMMON[:9] + OPTIONS + ("residual",)


def plan(model, H):
    n = len(H)
    row = prev.select(model, H, "plain")
    counts = np.array([np.count_nonzero(row), n, n])
    return np.stack([np.zeros(n, int), row, np.ones(n, int), np.full(n, 2)]), counts


def choose(gain, counts):
    net = 256 * gain - 0.0003 * counts - 0.04
    net[counts == 0] = -np.inf
    return int(np.argmax(np.round(np.r_[0.0, net], 12)))


def select(model, H, mode):
    if mode in ("device", "fixed", "plain"):
        return prev.select(model, H, mode)
    if mode == "residual":
        return prev.select(model, H, "row")
    if mode == "align":
        return np.zeros(len(H), int)
    ids, n = plan(model, H)
    if mode in OPTIONS:
        return ids[1 + OPTIONS.index(mode)]
    return ids[choose(H.mean(0) @ model[6], n)]


def train(seed):
    model = prev.train(seed)
    design = []
    outcomes = []

    def dev(s, k, t, r):
        def interpret(key, state, R, F, M, obs, dense=False):
            if key == "active" and dense:
                state["data"] = net.describe(R, F, M, obs, state, True)
            return agent.transfer(
                R, F, M, obs, state["old"], dense, stay=key == "static"
            )

        def extend(state, alt, info):
            X, Z = state["data"][:2]
            design.append(features(X, Z).mean(0))
            for key in OPTIONS:
                alt[key] = full(model, X, Z, key)[0]

        def grade(target, groups, pred, kw, record, state):
            def pair(x):
                return (pred[x] == target).reshape(-1, 2).all(1).mean()

            outcomes.append([pair(key) - pair("protected") for key in OPTIONS])

        return agent.compare(
            s, k, t, r, 96, controls=(), interpret=interpret, extend=extend, after=grade
        )

    core.batch(seed + 4, dev)
    X = np.stack(design)
    Y = np.stack(outcomes)
    assert X.shape == (8, 8) and Y.shape == (8, 3)
    coef = np.linalg.solve(X.T @ X + 0.5 * np.eye(8), X.T @ Y)
    return [*model, coef, Y.sum(0)]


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
    alt.update({t: full(model, X, Z, t)[0] for t in (*OPTIONS, "residual")})
    state["base"] = Z[:, 1]
    extra = []
    H = features(X, Z)
    ids, counts = plan(model, H)
    gain = H.mean(0) @ model[6]
    which = choose(gain, counts)
    np.testing.assert_array_equal(ids[which], j)
    info["decision"] = (
        [int(which == i) for i in range(4)]
        + np.rint(96 * model[7]).astype(int).tolist()
        + np.rint(1.0e6 * gain).astype(int).tolist()
    )
    for t in ("plain", "residual", "fixed", "device"):
        ref = select(model, features(X, Z), t)
        extra.extend([int(not ref.any()), int((ref != 0).sum()), int((ref != j).sum())])
    info["routing"] = extra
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
    grades = []

    def env(s, t, old=False, regime=None):
        obj = agent.device(s, t, old, regime)
        if not old:
            grades.append(obj[-1])
        return obj

    def interpret(key, state, R, F, M, obs, dense=False):
        if key == "static":
            return agent.transfer(R, F, M, obs, state["old"], dense, stay=True)
        mode = {"residualfree": "residual", "alignfree": "align"}.get(key, "row")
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

        def sse(z):
            return grades[-1](z, -1, -1, -1)[6]

        kw["info"]["error"] = [sse(state["base"]), sse(state["z"])]
        np.testing.assert_array_equal(pred["protected"], pred["fullroute"])

    return agent.compare(
        seed,
        k,
        trained,
        rate,
        n,
        environment=env,
        controls=("residualfree", "alignfree"),
        interpret=interpret,
        extend=extend,
        after=extra,
    )


def study(seeds):
    return [net.batch(s, trial, train) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
