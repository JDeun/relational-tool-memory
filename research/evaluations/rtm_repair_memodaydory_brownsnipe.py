"""Device-local independent cues versus persistent null and returning laws."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_alderlark as before

ref = before.gen
b, z, l, a, h, d, c, f, fit = (
    ref.b,
    ref.z,
    ref.l,
    ref.a,
    ref.h,
    ref.d,
    ref.c,
    ref.f,
    ref.fit,
)
env, margin, d0 = ref.env, ref.margin, ref.d0
P, W, signed = ref.P, ref.W, ref.signed
N = 16
SEEDS = range(110501001, 110501005)
RATES = np.array([[0.93, 0.81], [0.51, 0.32]])
DUE = np.array([1.0, 0.88, 0.74])
PATHS = (
    (1, 3),
    (18, 7),
    (19, 22),
    (2, 28),
    (23, 25),
    (9, 35),
    (22, 14),
    (33, 22),
    (31, 4),
    (27, 9),
    (20, 13),
    (6, 15),
)
LEVELS = (0.0, 0.08, 0.16, 0.24, 0.32)


def links(rng):
    rows = np.array([np.repeat(f.S, (p * 32).astype(int), axis=0) for p in ref.DISTR])
    weak = np.vstack([f.S, rows[15][1::2]])
    return np.concatenate([rows, weak[None]])[:, :, rng.permutation(4)]


def train(rng):
    rates = (1 + (rng.random((160, 2, 2)) < RATES).sum(0)) / 162

    def rate(v):
        return (1 + (rng.random(1920) < v).sum()) / 1922

    m = d.model(
        np.broadcast_to(rates[:, None], (2, 3, 2)),
        1 - 2 * rate(0.085),
        1 - 2 * rate(0.105),
        rate(0.245),
        rate(0.205),
    )
    return m._replace(prior=h.unit(m.prior * (d.K != 2))), 1 - 2 * rate(0.055)


def generate(rng, n, wires, modes):
    shape = n, 4
    modes = np.broadcast_to(modes, (n,))
    r = wires[modes, rng.integers(32, size=n)]
    sign = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.245)
    k = rng.integers(2, size=n)
    b = (rng.random(n) < 0.205).astype(int)
    a = c.natural(
        k[:, None], sign * c.drawsign(rng, shape, 0.085), c.drawsign(rng, shape)
    )
    drive = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.105),
        c.drawsign(rng, shape),
        rng.random(shape),
        RATES[b],
        1 - 2 * b,
    )
    end = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.085),
        rng.integers(2, size=shape),
        c.drawsign(rng, shape, 0.065),
    )
    v = c.Device(
        sign, k, b, (a.prod(-1),), drive, rng.integers(3, size=shape), np.zeros(n), end
    )
    g = sign * r * (1 - 2 * k[:, None]) * c.drawsign(rng, shape, 0.055)
    bad = rng.random(n) < 0.16
    return v, np.where(bad[:, None], c.drawsign(rng, shape), g), bad


def draw(rng, n, wires, modes):
    return generate(rng, n, wires, modes)[:2]


def start(rng, v):
    n = len(v.task)
    i = rng.integers(4, size=n)
    j = (i + rng.integers(1, 4, size=n)) % 4
    return f.p.Event(
        v.history,
        2 * i,
        c.observe(v, 2 * i),
        2 * j + 1,
        np.full(n, c.CANCEL),
        DUE[v.task[:, 0]],
    )


def setup(seed, rng):
    base, head, dec = b.i.fit(seed, rng)
    net, rho = train(rng)
    return base, head, dec[0], net, rho, f.kernel(rho), links(rng)


def history(rng, wires, u):
    old, g = draw(rng, 80, wires, u)
    pre = start(rng, old)
    return z.execute(old, pre, pre.j), g


def batch(system, rng, mode):
    base, _head, D, _net, _rho, _k, wires = system
    v, obs = draw(rng, N, wires, mode)
    event = start(rng, v)
    x, _ = l.extended(rng, obs, 8)
    trunk = base.layer(x, 0)
    cue = (trunk[:, -1] @ D).sign()
    x = base.layer(trunk, 1)
    args, plain = a.layer_inputs(base, x)
    return v, obs, event, x, cue, args, plain


def evidence(net, k, event, obs):
    return b.e.likelihood(net, k, event, obs) @ P.T


reset = before.reset


def prior(net, k, event, obs):
    return ref.startlaw(evidence(net, k, event, obs))


def scan(s, like, pair, eps):
    return before.scan(s, (1 - eps) * like + eps / 16, pair)


def collect(net, k, wires, rng, paths):
    out = []
    for u, v in paths:
        old, g = history(rng, wires, u)
        p = prior(net, k, old, g)
        rows = []
        labels = []
        for mode in (u, v, v, u):
            dev, obs, bad = generate(rng, 16, wires, mode)
            first = start(rng, dev)
            log = z.execute(dev, first, first.j)
            rows.append(evidence(net, k, log, obs))
            labels.append(bad)
        out.append((p, np.concatenate(rows), np.concatenate(labels)))
    return out


def trainparams(net, k, wires, rng):
    pool = [p for p in product(range(35), repeat=2) if p[0] != p[1] and p not in PATHS]
    tr = collect(
        net, k, wires, rng, [pool[i] for i in rng.choice(len(pool), 24, replace=False)]
    )
    series = [(p, like.reshape(4, 16, 35)) for p, like, _ in tr]
    pair = before.GRID[
        int(
            np.argmin(
                np.array([before.loss(series, 35, v) for v in before.GRID]).round(12)
            )
        )
    ]
    losses = [
        sum(scan(reset(p, 35), like, pair, e)[2] for p, like, _ in tr) for e in LEVELS
    ]
    return {"pair": pair, "eps": LEVELS[int(np.argmin(np.array(losses).round(12)))]}


def calibrate(system, rng):
    return trainparams(system[3], system[5], system[6], rng)


def risk(p, like, eps):
    return eps / ((p * like).sum(1) * 16 * (1 - eps) + eps)


def grade(test, pair, eps):
    labels = []
    probs = []
    loss = 0.0
    false = 0
    count = 0
    delay = []
    null = []
    for (u, v), (p, like, bad) in zip(PATHS, test, strict=True):
        pred, _, cost = scan(reset(p, 35), like, pair, eps)
        loss += cost
        labels.extend(bad)
        probs.extend(risk(pred, like, eps))
        mode = np.repeat([u, v, v, u], 16)
        hit = pred[:, 22] > 0.5
        false += int((hit & (mode != 22)).sum())
        count += int((mode != 22).sum())
        null.extend(hit[mode == 22])
        back = np.where(pred[48:].argmax(1) == u)[0]
        delay.append(int(back[0]) if len(back) else 16)
    r, y = np.array(probs), np.array(labels)
    assert np.all((r >= 0) & (r <= 1))
    idx = np.digitize(r, [0.1, 0.15, 0.2, 0.3])
    bins = [
        [int((idx == j).sum()), float(r[idx == j].sum()), int(y[idx == j].sum())]
        for j in range(5)
    ]
    return {
        "eps": eps,
        "loss": loss / len(y),
        "brier": float(np.mean((r - y) ** 2)),
        "fp": [false, count],
        "tp": [int(sum(null)), len(null)],
        "delay": delay,
        "bins": bins,
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    net, rho = train(rng)
    k, wires = f.kernel(rho), links(rng)
    params = trainparams(net, k, wires, rng)
    test = collect(net, k, wires, rng, PATHS)
    return {
        "params": params,
        "rows": [grade(test, params["pair"], e) for e in (0.0, params["eps"], 0.32)],
    }


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
