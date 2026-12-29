"""Use learned action scores to route a single prospective update."""

import json

import numpy as np
import rtm_repair_memodaydory_palebrookfalcon as b
from rtm_repair_memodaydory_palebrookfalcon import a

SEEDS = range(168501001, 168501005)


def features(w):
    o, r = a.a.values(w.z)
    m = a.a.combine(o, r, w.z.q)
    return np.column_stack(
        [o, r, 2 * w.z.q - 1, w.d, abs(w.d), 2 * w.u - 1, w.lam, m, np.ones(len(o))]
    )


def forward(net, x):
    h = np.tanh(x @ net[0])
    y = np.column_stack([h, np.ones(len(h))])
    return y @ net[1], y


def expanded(net, x):
    h = np.tanh(x[:, :-1] @ net[0][:-1] + net[0][-1])
    return h @ net[1][:-1] + net[1][-1]


def objective(net, x, y, weight):
    z, h = forward(net, x)
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    idx = np.arange(len(y))
    value = -float((np.log(p[idx, y]) * weight).mean())
    p[idx, y] -= 1
    p *= weight[:, None] / len(y)
    return value, [x.T @ ((p @ net[1][:-1].T) * (1 - h[:, :-1] ** 2)), h.T @ p]


def gradient(net, x, y, w):
    def f():
        return objective(net, x, y, w)

    grad = f()[1]
    eps = 1e-5
    err = 0.0
    for t, v in enumerate(net):
        for j in (0, v.size // 2, v.size - 1):
            z = v.flat[j]
            v.flat[j] = z + eps
            right = f()[0]
            v.flat[j] = z - eps
            left = f()[0]
            v.flat[j] = z
            err = max(err, abs((right - left) / (2 * eps) - grad[t].flat[j]))
    assert err < 1e-6
    return float(err)


def training(seed, n=32768):
    rng = np.random.default_rng(seed + 10000)

    def uniform(l, h):
        return rng.uniform(l, h, n)

    z = a.a.World(
        rng,
        n,
        (
            uniform(0.15, 0.85),
            uniform(0.5, 0.95),
            uniform(0.51, 0.92),
            uniform(0.51, 0.92),
        ),
    ).obs
    return a.View(z, uniform(-1, 1), uniform(0.5, 1), uniform(0, 0.85))


def fit(seed, x, y, w):
    rng = np.random.default_rng(seed + 4000)
    net = [rng.normal(0, 0.25, (x.shape[1], 24)), rng.normal(0, 0.25, (25, 4))]
    err = gradient(net, x[:64], y[:64], w[:64])

    def loss():
        return objective(net, x[:1024], y[:1024], w[:1024])[0]

    before = loss()
    m = [np.zeros_like(v) for v in net]
    s = [np.zeros_like(v) for v in net]
    for i, j in enumerate(range(0, len(y), 128), 1):
        sl = slice(j, j + 128)
        _, gr = objective(net, x[sl], y[sl], w[sl])
        for h, g in enumerate(gr):
            m[h] = 0.9 * m[h] + 0.1 * g
            s[h] = 0.999 * s[h] + 0.001 * g * g
            net[h] -= (
                0.025 * m[h] / (1 - 0.9**i) / (np.sqrt(s[h] / (1 - 0.999**i)) + 1e-8)
            )
    return net, [before, loss(), err]


def train(seed):
    w = training(seed)
    v = b.gains(w)
    return fit(seed, features(w), a.choice(v), 1 + 50 * v.max(0))


def route(w, net, fn=features):
    ix = np.flatnonzero(~b.stable(w)[1])
    x = fn(a.view_at(w, ix))
    logits = forward(net, x)[0]
    d = expanded(net, x)
    err = float(abs(logits - d).max(initial=0.0))
    assert err < 2e-12 and np.array_equal(logits.argmax(1), d.argmax(1))
    act = np.full(len(w.u), 3)
    act[ix] = logits.argmax(1)
    return act, ix, err


def update(z, act, y):
    o, r = a.a.values(z)
    q = z.q.copy()
    for j, v in enumerate((o, r)):
        k = act == j
        noise = a.G * y[k]
        v[k] = (v[k] + noise) / (1 + noise * v[k])
    k = act == 2
    q[k] = q[k] * (1 + a.G * y[k]) / (1 + a.G * y[k] * (2 * q[k] - 1))
    return a.a.combine(o, r, q)


def predict(w, x, act, y, ix):
    out = a.decide(w, x, 0.0)
    sub = a.view_at(w, ix)
    out[ix] = a.decide(sub, x[ix], update(sub.z, act[ix], y[ix]))
    return out


def trial(seed, k, net, n=2048):
    job = a.Task(seed, k, n)
    w = job.observe()
    act, ix, err = route(w, net)
    alt = w._replace(z=a.c.r.erase(w.z))
    rev = w._replace(z=a.c.r.reverse(job.w))
    dynamic = b.select(w)[0]
    safe = b.select(w, True)[0]
    actions = {
        "memory": act,
        "dynamic": dynamic,
        "safe": safe,
        "recent": np.ones_like(act),
        "erase": route(alt, net)[0],
        "reverse": route(rev, net)[0],
        "sign": a.e.choose(*a.e.expected(*a.e.stats(w.z))),
    }
    replies = {key: job.ask(i) for key, i in actions.items()}
    x = job.reveal()
    pred = {"none": a.decide(w, x, a.e.stats(w.z)[0])}
    for key, i in actions.items():
        z = {"erase": alt, "reverse": rev}.get(key, w)
        pred[key] = predict(z, x, i, replies[key], ix)
    pred["recent"] = a.decide(w, x, b.last(w, replies["recent"]))
    pred["safe"] = np.maximum(pred["none"], pred["safe"])
    ref = a.posterior(w.z, act, replies["memory"])
    err = max(err, float(abs(ref - update(w.z, act, replies["memory"])).max()))
    pred["direct"] = a.decide(w, x, ref)
    return job.score(
        pred,
        err,
        {
            "route": a.counts(act),
            "comparison": [
                int((act != dynamic).sum()),
                int((dynamic < 3).sum()),
                len(ix),
            ],
        },
    )


def batch(seed):
    net, stat = train(seed)
    return [stat, [trial(seed + 100 * k, k, net) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
