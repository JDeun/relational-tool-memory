"""Train a prospective operator to choose a single pre-event check."""

import json

import numpy as np
import rtm_repair_memodaydory_cedarplainmartin as e
from rtm_repair_memodaydory_aldercrestrail import r
from rtm_repair_memodaydory_cedarplainmartin import a, b, c
from rtm_repair_memodaydory_fernwatertern import check, initial, inputs, loss

SEEDS = range(167101001, 167101005)


def cost(g, v):
    return (1 - g + 0.25 * (1 - v)).T


def train(seed):
    mix = False
    rng = np.random.default_rng(seed + 10000)
    n = 16384

    def draw(*x):
        return rng.choice(x, n)

    w = a.World(
        rng,
        n,
        (
            draw(0.15, 0.5, 0.85),
            draw(0.5, 0.8, 0.95),
            draw(0.55, 0.70, 0.80, 0.95),
            draw(0.55, 0.70, 0.80, 0.95),
        ),
    )
    x = inputs(w.obs)
    # Use squared distances to zero to represent conditional action costs.
    dist = np.sqrt(cost(*e.expected(*e.stats(w.obs))))
    y = np.zeros((n, 1))
    net = initial(seed)
    err = check(net, x[:, :32], dist[:32], y[:32], mix)
    start = loss(net, x[:, :1024], dist[:1024], y[:1024], mix)[0]
    m = [np.zeros_like(v) for v in net]
    s = [np.zeros_like(v) for v in net]
    for step, j in enumerate(range(0, n, 128), 1):
        ix = slice(j, j + 128)
        _, grad = loss(net, x[:, ix], dist[ix], y[ix], mix)
        for i, g in enumerate(grad):
            m[i] = 0.9 * m[i] + 0.1 * g
            s[i] = 0.999 * s[i] + 0.001 * g * g
            net[i] -= (
                0.025
                * (m[i] / (1 - 0.9**step))
                / (np.sqrt(s[i] / (1 - 0.999**step)) + 1e-8)
            )
    end = loss(net, x[:, :1024], dist[:1024], y[:1024], mix)[0]
    return net, [start, end, err]


def posterior(z, action, reply):
    o, recent = a.values(z)
    q = z.q
    t = e.G * reply
    out = np.empty(len(q))
    for i in range(3):
        k = action == i
        if i == 0:
            x = (o[k] + t[k]) / (1 + t[k] * o[k])
            out[k] = a.combine(x, recent[k], q[k])
        elif i == 1:
            y = (recent[k] + t[k]) / (1 + t[k] * recent[k])
            out[k] = a.combine(o[k], y, q[k])
        else:
            s = q[k] * (1 + t[k]) / (1 + t[k] * (2 * q[k] - 1))
            out[k] = a.combine(o[k], recent[k], s)
    return out


def ask(w, seed, z, act):
    return posterior(z, act, e.Check(w, seed).ask(act))


def policy(z, net):
    return r.scan(net, inputs(z))[0].argmax(1)


def compare(w, z, seed, net):
    x = inputs(z)
    prob = r.scan(net, x)[0]
    alt = r.expanded(net, x)
    action = prob.argmax(1)
    assert np.array_equal(action, alt.argmax(1))
    reply = e.Check(w, seed).ask(action)
    beta = posterior(z, action, reply)
    m, state, cross = e.stats(z)
    ref = e.after(m, state, cross, action, reply)
    err = max(float(abs(prob - alt).max()), float(abs(beta - ref).max()))
    g, v = e.expected(m, state, cross)
    optimal = cost(g, v).round(12).argmin(1)
    recent = np.ones_like(action)
    last = e.Check(w, seed).ask(recent)
    rates = {
        "memory": beta,
        "direct": ref,
        "flat": 0.0,
        "dynamic": m,
        "recent": (state[1] + e.G * last) / (1 + e.G * last * state[1]),
        "exact": ask(w, seed, z, e.choose(g, v)),
        "square": ask(w, seed, z, v.round(12).argmax(0)),
        "optimal": ask(w, seed, z, optimal),
    }
    return (
        rates,
        err,
        {"route": r.routes(prob), "other": [int((action != optimal).sum())]},
    )


def trial(seed, k, net, model, n=2048):
    w, job, log = c.draw(seed, k, n, 6 + 4 * (k % 2))
    rates, err, info = compare(w, w.obs, seed, net)
    for key, z in [("erase", r.erase(w.obs)), ("reverse", r.reverse(w))]:
        rates[key] = ask(w, seed, z, policy(z, net))
    return c.report(job.t, model, log, rates, err, info)


def batch(seed):
    net, stat = train(seed)
    model = b.fit(seed)
    return [stat, [trial(seed + 100 * k, k, net, model) for k in a.a.CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
