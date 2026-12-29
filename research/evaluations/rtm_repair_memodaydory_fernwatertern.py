"""Fit a recurrent choice of three different posterior operators."""

import json

import numpy as np
import rtm_repair_memodaydory_rosebaywarbler as a

SEEDS = range(166301001, 166301005)
WIDTH = 12


def inputs(z):
    x, y, u, v, q = z
    return np.stack(
        np.broadcast_arrays(x, y, 2 * u - 1, 2 * v - 1, 2 * q - 1, np.ones_like(q)),
        axis=-1,
    )


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def initial(seed):
    r = np.random.default_rng(seed + 4000)
    return [r.normal(0, 0.24, (6 + WIDTH, WIDTH)), r.normal(0, 0.24, (WIDTH + 1, 3))]


def scan(net, x, h=None):
    w, v = net
    if h is None:
        h = np.zeros((x.shape[1], WIDTH))
    tape = []
    for signal in x:
        row = np.column_stack([signal, h])
        h = np.tanh(row @ w)
        tape.append((row, h))
    out = np.column_stack([h, np.ones(len(h))])
    return softmax(out @ v), out, tape


def expanded(net, x):
    w, v = net
    h = np.zeros((x.shape[1], WIDTH))
    for signal in x:
        h = np.tanh(signal @ w[:6] + h @ w[6:])
    return softmax(h @ v[:-1] + v[-1])


def loss(net, x, experts, y, mix=False):
    p, out, tape = scan(net, x)
    if mix:
        diff = (p * experts).sum(1, keepdims=True) - y
        cost = diff**2
        g = 2 * diff * experts
    else:
        g = (experts - y) ** 2
        cost = (p * g).sum(1)
    delta = p * (g - (g * p).sum(1, keepdims=True)) / len(p)
    dv = out.T @ delta
    dh = delta @ net[1][:-1].T
    dw = np.zeros_like(net[0])
    for row, h in reversed(tape):
        dz = dh * (1 - h**2)
        dw += row.T @ dz
        dh = dz @ net[0][6:].T
    return float(cost.mean()), [dw, dv]


def check(net, x, e, y, mix):
    def f():
        return loss(net, x, e, y, mix)

    _, grad = f()
    eps = 1e-5
    err = 0.0
    for i, w in enumerate(net):
        for j in (0, w.size // 2, w.size - 1):
            z = w.flat[j]
            w.flat[j] = z + eps
            hi = f()[0]
            w.flat[j] = z - eps
            lo = f()[0]
            w.flat[j] = z
            err = max(err, abs((hi - lo) / 2 / eps - grad[i].flat[j]))
    assert err < 1e-6
    return float(err)


def train(seed, mix=False):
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
    e = experts(w.obs)
    y = w._target[:, None]
    net = initial(seed)
    err = check(net, x[:, :32], e[:32], y[:32], mix)
    start = loss(net, x[:, :1024], e[:1024], y[:1024], mix)[0]
    m = [np.zeros_like(v) for v in net]
    s = [np.zeros_like(v) for v in net]
    for step, j in enumerate(range(0, n, 128), 1):
        ix = slice(j, j + 128)
        _, grad = loss(net, x[:, ix], e[ix], y[ix], mix)
        for i, g in enumerate(grad):
            m[i] = 0.9 * m[i] + 0.1 * g
            s[i] = 0.999 * s[i] + 0.001 * g * g
            net[i] -= (
                0.025
                * (m[i] / (1 - 0.9**step))
                / (np.sqrt(s[i] / (1 - 0.999**step)) + 1e-8)
            )
    end = loss(net, x[:, :1024], e[:1024], y[:1024], mix)[0]
    return net, [start, end, err]


def experts(z):
    return np.column_stack([*a.values(z), np.zeros_like(z.q)])


def choose(z, probs):
    route = probs.argmax(1)
    beta = np.zeros(len(route))
    for j, (obs, acc) in enumerate(((z.old, z.u), (z.recent, z.v))):
        keep = route == j
        beta[keep] = a.mean(obs[:, keep].sum(0), acc[keep])
    return beta


def reverse(w):
    return w.obs._replace(q=a.posterior(w.pi, w.c, -w.cue))


def erase(z):
    return z._replace(old=np.zeros_like(z.old), u=np.full_like(z.u, 0.5))


def router(z, net):
    return choose(z, scan(net, inputs(z))[0])


def routes(p):
    return np.bincount(p.argmax(1), minlength=3).tolist()


def compare(w, net):
    z = w.obs
    x = inputs(z)
    p = scan(net, x)[0]
    d = expanded(net, x)
    err = float(abs(p - d).max())
    e = experts(z)
    ref = e[np.arange(len(e)), d.argmax(1)]
    beta = choose(z, p)
    assert err < 2e-12 and np.array_equal(beta, ref)
    return (
        {
            "memory": beta,
            "direct": ref,
            "soft": (p * e).sum(1),
            "dynamic": a.direct(z),
            "old": e[:, 0],
            "recent": e[:, 1],
            "erase": router(erase(z), net),
            "reverse": router(reverse(w), net),
        },
        err,
        routes(p),
    )


def trial(seed, k, net, n=2048):
    w = a.draw(seed, k, n)
    vals, err, count = compare(w, net)
    pred = a.votes(vals)
    return w.score(
        pred,
        error=err,
        info={"route": count},
        tied=int((abs(vals["memory"]) <= 1e-12).sum()),
        changed=int((pred["memory"] != pred["recent"]).sum()),
    )


def batch(seed):
    net, stat = train(seed)
    return [stat, [trial(seed + 100 * k, k, net) for k in a.a.CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
