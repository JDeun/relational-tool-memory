"""Drive the next tool setting by the expected change in a binary report decision."""

import functools
import json
import operator

import numpy as np
import rtm_repair_memodaydory_amberstreamfinch as net
from rtm_repair_memodaydory_amberstreamfinch import COMMON, agent, core, u
from rtm_repair_memodaydory_mistyplainlark import options, score, support

SEEDS = range(212301001, 212301005)


def gain(target, q, p, mass, gap):
    z = target @ p
    U = (q * p) @ target.T
    return 0.5 * np.maximum(0.0, abs(U) * gap[:, None] - abs(z) * mass[:, None]).mean(1)


def brute(target, q, p, mass, gap):
    forecast = np.stack([1.0 + target, 1.0 - target], axis=2) / 2
    base = (forecast.transpose(0, 2, 1) @ p).max(1)
    total = -mass[:, None] * base
    for sign in (-1, 1):
        joint = (mass[:, None] + sign * gap[:, None] * q) * p / 2
        sums = joint @ forecast.transpose(0, 2, 1).reshape(-1, len(p)).T
        total += sums.reshape(len(q), -1, 2).max(2)
    return total.mean(1)


def observe(par, state, s, R, F, M, ask, prior, key):
    held, X, r = options(s, R)
    y = np.empty(384, int)
    y[:288] = ask(X[:288], r[:288])
    gap = u.p.context(R)[1]
    mass = np.sort(R.reshape(len(held), -1), axis=1)[:, -2:].sum(1)
    assert not held[r].any()
    logits, predict, kept = support(R, M, (X[:288], r[:288], y[:288]), state["old"])
    tail = predict(F.reshape(-1, 6)[held], np.flatnonzero(held))
    features = net.describe(R, F, M, (X[:288], r[:288], y[:288]), state)
    neural = net.evaluate(par["channel"], features)[0]
    tail = 0.5 * (tail + neural[held, None])
    history = []
    for j in range(288, 384, 16):
        sl = slice(j, j + 16)
        rr = np.repeat(r[sl], 64)
        qs = predict(np.tile(core.GRID, (16, 1)), rr)
        p = core.normalize(logits)
        local, _ = score(tail, qs, p, mass[rr], gap[rr])
        val = gain(tail, qs, p, mass[rr], gap[rr])
        if key == "active":
            ref = brute(tail, qs, p, mass[rr], gap[rr])
            np.testing.assert_allclose(ref, val, atol=1.0e-12, rtol=0.0)
        val = val.reshape(16, 64)
        local = local.reshape(16, 64)
        best = np.argmax(np.round(val, 13), axis=1)
        own = np.argmax(np.round(local, 13), axis=1)
        quiet = val.max(1) < 1.0e-12
        best[quiet] = X[sl][quiet].astype(int) @ (1 << np.arange(6))
        if key == "active":
            X[sl] = core.GRID[best]
        elif key == "varfree":
            X[sl] = core.GRID[own]
        else:
            assert key == "randomfree"
        y[sl] = ask(X[sl], r[sl])
        reply = predict(X[sl], r[sl])
        actual = X[sl].astype(int) @ (1 << np.arange(6))
        v = val[np.arange(16), actual]
        a = local[np.arange(16), actual]
        history.append(
            [
                int(np.count_nonzero(best != own)),
                int(np.count_nonzero(v > 1.0e-12)),
                float(v.sum()),
                float(a.sum()),
                float(val.mean(1).sum()),
            ]
        )
        logits = core.update(logits, reply, mass[r[sl]], gap[r[sl]], y[sl])
    num, live, util, owncost, avg = np.sum(history, axis=0)
    state[key + "trace"] = [
        kept,
        int(num),
        int(live),
        int(np.rint(1e9 * util)),
        int(np.rint(1e9 * owncost)),
        int(np.rint(1e9 * avg)),
    ]
    return (
        (X, r, y),
        held,
        [
            int(held.sum()),
            len(held),
            len(np.unique(r)),
            len(np.unique(r[288:])),
            int(np.rint(1e6 * (util - avg))),
            int(np.rint(gap[r[288:]].sum() * 1.0e6)),
        ],
    )


def after(target, groups, pred, kw, record, state):
    keys = ("active", "varfree", "randomfree")
    kw["info"]["planning"] = functools.reduce(
        operator.iadd, (state[key + "trace"] for key in keys), []
    )
    assert len({state[key + "trace"][0] for key in keys}) == 1
    for key in keys[1:]:
        assert kw["info"]["vs" + key][1] == 384


def trial(seed, k, trained, rate, par, n=256):
    def interpret(key, state, R, F, M, obs, dense=False):
        if key == "static":
            return agent.transfer(R, F, M, obs, state["old"], dense, stay=True)
        data = net.describe(R, F, M, obs, state, dense)
        mode = "channel"
        if key == "active" and not dense:
            state["data"] = data
        if dense:
            for x, v in zip(data[:2], state["data"][:2], strict=True):
                np.testing.assert_allclose(x, v, atol=2.0e-12, rtol=0.0)
        return net.evaluate(par[mode], data, mode, dense)

    def extend(state, alt, info):
        net.common(state, par, alt, info)

    def extra(target, groups, pred, kw, record, state):
        record["compare"].extend(COMMON)
        after(target, groups, pred, kw, record, state)

    def ask(*args):
        return observe(par, *args)

    return agent.compare(
        seed,
        k,
        trained,
        rate,
        n,
        controls=("randomfree", "varfree"),
        observe=ask,
        interpret=interpret,
        extend=extend,
        after=extra,
    )


def study(seeds):
    return [net.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
