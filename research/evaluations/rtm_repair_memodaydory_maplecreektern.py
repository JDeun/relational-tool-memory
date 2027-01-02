"""Shrink predicted gain toward device means and charge one shared setup."""

import json

import numpy as np
from rtm_repair_memodaydory_cedarheathwren import (
    agent,
    cheap,
    core,
    experts,
    features,
    gate,
    net,
    run_expert,
    train,
    u,
)
from rtm_repair_memodaydory_cedarheathwren import (
    select as baseline,
)

SEEDS = range(214901001, 214901005)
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
    "plain",
    "shrink",
    "setup",
)


def decision(score, scale=0.25, cost=0.04):
    mu = score.mean(0)
    margins = np.rint((mu + scale * (score - mu) - 0.0003) * 1e12).astype(np.int64)
    pref = np.column_stack([np.zeros(len(score), dtype=np.int64), margins])
    ids = np.argmax(pref, axis=1)
    if pref.max(1).sum() <= round(cost * 1e12):
        ids.fill(0)
    return ids


def select(model, H, mode):
    if mode in ("device", "fixed", "plain"):
        return baseline(model, H, mode)
    return decision(
        H @ model[4], 1.0 if mode == "setup" else 0.25, 0 if mode == "shrink" else 0.04
    )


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
    alt.update({t: full(model, X, Z, t)[0] for t in ("plain", "shrink", "setup")})
    state["base"] = Z[:, 1]
    extra = []
    for t in ("plain", "shrink", "setup", "device"):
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
        mode = {"plainfree": "plain", "devicefree": "device"}.get(key, "row")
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
        controls=("plainfree", "devicefree"),
        interpret=interpret,
        extend=extend,
        after=extra,
    )


def study(seeds):
    return [net.batch(s, trial, train) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
