"""Learn sparse corrections to the four-term operator from independent tool replies."""

import json

import numpy as np
import rtm_repair_memodaydory_amberstreamfinch as net
from rtm_repair_memodaydory_amberstreamfinch import agent, gate

SEEDS = range(217901001, 217901005)
BASE = ("fourfree", "alignfree", "neuralfree")
ALT = (
    "aligned",
    "channel",
    "half",
    "allrows",
    "noslots",
    "oppslots",
    "nofault",
    "fixedgain",
)


def signs(f):
    return np.sign(np.round(f, 10))


def evidence(F, M, obs, pick):
    x, r, y = obs
    test = gate.apply(x, M[r], pick)
    bad = signs(test) * y < 0
    hits = np.bincount(r, weights=bad, minlength=len(M))
    count = np.bincount(r, minlength=len(M))
    return (hits + 1) / (count + 2), bad.mean()


def design(f, a, b, X, Z, risk):
    local, avg = risk
    wrong = (signs(f) != signs(a)) | (signs(f) != signs(b))
    H = np.column_stack(
        [
            X[:, 0],
            X[:, 1],
            abs(f),
            abs(a),
            abs(b),
            abs(a - b),
            abs(f - a),
            abs(f - b),
            abs(f - X[:, 2]),
            Z[:, 5:8],
            local - 0.5,
            avg * X[:, 0],
        ]
    )
    return H, wrong, 0.5 * (a + b) - f


def solve(U, r):
    w = np.linalg.solve(U.T @ U + 0.5 * np.eye(U.shape[1]), U.T @ r)
    test = np.linalg.lstsq(
        np.vstack([U, np.sqrt(0.5) * np.eye(len(w))]),
        np.r_[r, np.zeros(len(w))],
        rcond=None,
    )[0]
    np.testing.assert_allclose(w, test, rtol=0.0, atol=2.0e-12)
    return w


def train(seed):
    rows = net.development(seed)
    expert = net.optimize(seed, tuple(col[:512] for col in rows), "channel")
    pieces = []
    for k in range(8):
        s = seed + 44 + 100 * k
        state = net.prior(s, k)
        R, F, M, _, ask, _ = agent.device(s, k)
        obs, held, _ = net.observations(s, R, ask)
        X, Z, _, _ = net.describe(R, F, M, obs, state)
        f, pick = gate.decode(R, F, M, obs, state["old"], style="four")
        b = net.forward(expert, X, Z)[0]
        H, wrong, v = design(f, Z[:, 1], b, X, Z, evidence(F, M, obs, pick))
        j = net.fresh(s, 36).choice(np.flatnonzero(held), 64)
        sl = slice(512 + k * 64, 576 + k * 64)
        np.testing.assert_array_equal(X[j], rows[0][sl])
        np.testing.assert_array_equal(Z[j], rows[1][sl])
        t = rows[-1][sl]
        d = X[j, 1]
        mask = wrong[j]
        pieces.append(((H[j] * (d * v[j])[:, None])[mask], (t - d * f[j])[mask]))
    U, r = (np.concatenate(col) for col in zip(*pieces, strict=True))
    return expert, solve(U, r)


def mix(f, H, wrong, v, w, full=False):
    g = np.zeros(len(f))
    if full:
        g = np.clip(H @ w, 0.0, 1.0) * wrong
    else:
        g[wrong] = np.clip(H[wrong] @ w, 0.0, 1.0)
    return f + g * v, g


def forecast(R, F, M, obs, state, model, dense=False, mode="active"):
    X, Z, ids, p = net.describe(R, F, M, obs, state, dense)
    expert, w = model
    f, pick = gate.decode(
        R, F, M, obs, state["old"], dense, "ignore" if mode == "noslots" else "four"
    )
    if mode == "noslots":
        Z = net.erase(Z)
    if mode == "oppslots":
        Z = net.reverse(Z)
    b = net.forward(expert, X, Z, expand=dense)[0]
    H, wrong, v = design(f, Z[:, 1], b, X, Z, evidence(F, M, obs, pick))
    z, g = mix(f, H, wrong, v, w, dense)
    return z, ids, p, (X, Z, f, b, H, wrong, v, g)


def trial(s, k, t, r, model, n=256):
    def interpret(key, state, R, F, M, obs, dense=False):
        if key in ("alignfree", "static"):
            return agent.transfer(
                R, F, M, obs, state["old"], dense, stay=key == "static"
            )
        z, ids, p, data = forecast(R, F, M, obs, state, model, dense)
        if key == "neuralfree":
            return data[3], ids, p
        if not dense:
            state["data"] = data
        else:
            for a, b in zip(data, state["data"], strict=True):
                np.testing.assert_allclose(a, b, atol=2.0e-12, rtol=0.0)
        return z, ids, p

    def extend(state, alt, info):
        _X, Z, f, b, H, wrong, v, g = state["data"]
        z = state["z"]
        np.testing.assert_array_equal(f, alt["four"])
        np.testing.assert_array_equal(f[~wrong], z[~wrong])
        w = model[1]
        alt.update(
            aligned=Z[:, 1],
            channel=b,
            half=f + 0.5 * wrong * v,
            allrows=f + np.clip(H @ w, 0.0, 1.0) * v,
            nofault=f + np.clip(H[:, :-2] @ w[:-2], 0.0, 1.0) * wrong * v,
            fixedgain=f + np.clip(w[0], 0.0, 1.0) * wrong * v,
        )
        for mode in ("noslots", "oppslots"):
            alt[mode] = forecast(
                state["R1"],
                state["F1"],
                state["M1"],
                state["obs"],
                state,
                model,
                mode=mode,
            )[0]
        info["rowswitch"] = [
            len(f),
            int(sum(wrong)),
            int(sum(g > 0)),
            int(sum(g == 1)),
            int(sum(signs(z) != signs(f))),
            round(g.sum() * 1e6),
            round(H[0, -1] * 1e6),
        ]

    def after(target, groups, pred, kw, record, state):
        record["compare"].extend(ALT)
        change = (pred["four"] != pred["protected"]).reshape(-1, 2).any(1)
        same = (pred["four"] == pred["aligned"]) & (pred["four"] == pred["channel"])
        pair = same.reshape(-1, 2).all(1)

        def correct(key):
            return (pred[key] == target).reshape(-1, 2).all(1)

        pre, post = correct("four"), correct("protected")
        kw["info"]["changedpairs"] = [
            int(x.sum())
            for flag in (pair, ~pair)
            for x in (flag, flag & change, flag & ~pre & post, flag & pre & ~post)
        ]

    return agent.compare(
        s, k, t, r, n, controls=BASE, interpret=interpret, extend=extend, after=after
    )


def study(seeds):
    return [net.batch(s, trial, train) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
