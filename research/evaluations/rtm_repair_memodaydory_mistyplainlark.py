"""Choose interventions from the downstream forecast of competing mappings."""

import functools
import json
import operator

import numpy as np
import rtm_repair_memodaydory_mapleislejay as model
from rtm_repair_memodaydory_granitepondtern import fresh, stream
from rtm_repair_memodaydory_mapleislejay import core, gate, u

SEEDS = range(211301001, 211301005)


def support(R, meta, obs, old):
    h = gate.Features(R, meta, obs)
    _, w, beta = model.posterior(h, old)
    ids = model.hypotheses(old)[0]
    keep = np.lexsort((np.arange(len(w)), -np.round(w, 14)))[:32]
    group = np.zeros((32, 4), int)
    val = np.zeros((32, 4))
    main = keep < 48
    group[main] = ids[keep[main]]
    val[main] = beta[keep[main]]
    one = keep > 48
    group[one, 0] = keep[one] - 49
    val[one, 0] = h.rhs[group[one, 0]] / h.diag
    tag = gate.tags(meta)

    def response(bits, rows):
        f = gate.net.design(bits)
        return (
            (tag[rows[:, None, None], group // 42] * f[:, group % 42] * val)
            .sum(2)
            .clip(-0.98, 0.98)
        )

    return np.log(w[keep].clip(1e-300)), response, int(np.rint(1.0e6 * w[keep].sum()))


def score(target, questions, p, mass, gap):
    Z = (questions - questions @ p[:, None]) * p
    center = target - target @ p[:, None]
    K = center.T @ center / len(target)
    dot = np.sum((Z @ K) * Z, axis=1)
    loc = (Z * questions).sum(1) ** 2
    den = mass**2 - (gap * (questions @ p)) ** 2
    mult = np.divide(mass * gap**2, den, out=np.zeros_like(den), where=den > 0)
    return np.maximum(dot, 0.0) * mult, loc * mult


def options(s, R):
    n = R.shape[1]
    rng = fresh(s, 34)
    held = np.zeros(2 * n, bool)
    a = rng.integers(2)
    for side in (0, 1):
        count = n // 4 + int((side == a) and n % 4 == 2)
        held[n * side + rng.permutation(n)[:count]] = True
    assert 4 * held.sum() == len(held)
    src = stream(s, 10)
    bits = src.choice([False, True], size=(384, 6))
    rows = src.choice(np.flatnonzero(~held), 384)
    return held, bits, rows


def observe(state, s, R, F, M, ask, prior, key):
    held, X, r = options(s, R)
    y = np.empty(384, int)
    y[:288] = ask(X[:288], r[:288])
    gap = u.p.context(R)[1]
    mass = np.sort(R.reshape(len(held), -1), axis=1)[:, -2:].sum(1)
    assert not held[r].any()
    logits, predict, kept = support(R, M, (X[:288], r[:288], y[:288]), state["old"])
    tail = predict(F.reshape(-1, 6)[held], np.flatnonzero(held))
    history = []
    for j in range(288, 384, 16):
        sl = slice(j, j + 16)
        rr = np.repeat(r[sl], 64)
        qs = predict(np.tile(core.GRID, (16, 1)), rr)
        p = core.normalize(logits)
        val, local = score(tail, qs, p, mass[rr], gap[rr])
        if key == "active":
            ref = core.utility(tail, qs, p, mass[rr], gap[rr]) / len(tail)
            np.testing.assert_allclose(ref, val, atol=1.0e-12, rtol=0.0)
        val = val.reshape(16, 64)
        local = local.reshape(16, 64)
        best = np.argmax(np.round(val, 13), axis=1)
        own = np.argmax(np.round(local, 13), axis=1)
        if key == "active":
            X[sl] = core.GRID[best]
        elif key == "localfree":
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
    keys = ("active", "localfree", "randomfree")
    kw["info"]["planning"] = functools.reduce(
        operator.iadd, (state[key + "trace"] for key in keys), []
    )
    assert len({state[key + "trace"][0] for key in keys}) == 1
    for key in keys[1:]:
        assert kw["info"]["vs" + key][1] == 384


def trial(seed, k, trained, rate, n=256):
    return model.compare(
        seed,
        k,
        trained,
        rate,
        n,
        controls=("randomfree", "localfree"),
        observe=observe,
        after=after,
    )


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
