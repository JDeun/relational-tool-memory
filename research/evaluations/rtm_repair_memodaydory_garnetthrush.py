"""Learn signed retention from resolved residuals and the actual recorded probe."""

import json
from fractions import Fraction as Q

import numpy as np
import rtm_repair_memodaydory_sandfinch as s
import rtm_repair_memodaydory_windmartin as prev

r, d, c = s.r, s.d, s.c
SEEDS = range(70501001, 70501013)


def signal(m, o):
    w = m[0][0]
    blind = c.norm(r.r.hide(o) @ w)
    return blind, c.norm(d.design(o) @ w) - blind


def evidence(m, b):
    hist, o = b
    # Only the two slot bits of x enter the history design. The new query
    # has the same bits; neither its outcome nor its telemetry is used.
    a = hist.action.ravel()
    proxy = type(o)(*(np.repeat(t, 4, axis=0) for t in o))._replace(
        events=hist.telemetry.reshape(-1, 2, 3)
    )
    h, v = signal(m, proxy)
    result = np.empty((len(a), 2))
    i = hist.mask.ravel()
    y = np.eye(4)[hist.confirmed.reshape(-1, 2)[i] @ r.KEY]
    result[i, 0] = np.sum(v[i] * (y - h[i]), 1)
    result[i, 1] = np.sum(v[i] ** 2, 1)
    f = m[0][1][d.strata(proxy)[~i], a[~i], 1]
    u = (f * v[~i]).sum(1)
    result[~i, 0] = u * (hist.reading.ravel()[~i] - (f * h[~i]).sum(1))
    result[~i, 1] = u * u
    return result.reshape(len(o.x), 4, 2)


def context(ev):
    own = ev.sum(1)
    other = (np.repeat(own.reshape(-1, 4, 2).sum(1), 4, axis=0) - own) / 3
    return np.column_stack((own, other))


def designs(x):
    one = np.ones(len(x))

    def quadratic(v):
        i, j = np.triu_indices(v.shape[1])
        return np.column_stack((one, v, v[:, i] * v[:, j]))

    return {
        "constant": one[:, None],
        "line": np.column_stack((one, x[:, :2])),
        "alone": quadratic(x[:, :2]),
        "whole": quadratic((x[:, :2] + 3 * x[:, 2:]) / 4),
        "joint": quadratic(x),
    }


def inputs(m, b):
    return context(evidence(m, b)), *signal(m, b.query)


def fit(data, key):
    x, h, v = data
    goal = (np.eye(4)[key] - h).ravel()
    return {
        k: c.ridge((v[:, :, None] * dsg[:, None, :]).reshape(len(goal), -1), goal, 1)
        for k, dsg in designs(x).items()
    }


def estimates(data, params):
    x, h, v = data
    coeff = {k: t @ params[k] for k, t in designs(x).items()}
    return {k: c.norm(h + z[:, None] * v) for k, z in coeff.items()}, coeff


def train(rng):
    m = r.train(rng)
    b, z = s.batch(rng, 1024)
    key = z.change @ r.KEY
    data = inputs(m, b)
    return (m, s.fit(s.inputs(m, b), key), fit(data, key)), data, key


def prepare(system, b):
    m, baseline, params = system
    data = inputs(m, b)
    prior, coeff = estimates(data, params)
    prior.update(s.predict(m, b, baseline))
    return data, prior, coeff


def trial(seed):
    rng = np.random.default_rng(seed)
    system, _, _ = train(rng)
    rows = []
    for i in range(5):
        b, z = s.batch(rng, 128, i)
        _, p, t = prepare(system, b)
        values = s.evaluate(system[0], b, z, p)
        values["negative"] = {k: int((v < 0).sum()) for k, v in t.items()}
        rows.append(values)
    return rows


def comparison(rows, method, ref):
    diff = np.array(
        [[i[method]["joint"][2] - i[method][ref][2] for i in seed] for seed in rows]
    )
    win, tie, lose, prob, _ = prev.signs(diff.sum(1).tolist())
    gain = diff.sum(0).tolist()
    total = sum(gain)
    return {
        "byenv": gain,
        "strict": total > max(0, *gain),
        "sign": [win, tie, lose, prob, Q(prob) <= Q(1, 160)],
    }


def study(seeds=SEEDS):
    rows = [trial(n) for n in seeds]
    summary = {
        k: {
            name: comparison(rows, k, name)
            for name in ("old", "hide", "query", "cross")
        }
        for k in ("own", "fixed")
    }
    return {"rows": rows, "summary": summary}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
