"""Learn corruption and reset rates on a separate permutation of the wires."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_meadowgull as m

g = m.world
z, c, generate, start, evidence = m.z, m.c, m.generate, m.start, m.evidence
draw, scan, reset = m.draw, m.scan, m.reset
SEEDS = range(112901001, 112901005)
RATES = [0.055, 0.125, 0.21, 0.27]
PATHS = (
    (1, 4),
    (5, 22),
    (14, 3),
    (15, 30),
    (32, 7),
    (31, 24),
    (2, 35),
    (22, 12),
    (11, 6),
    (21, 19),
    (25, 22),
    (0, 27),
)
GRID = list(product((0.4, 0.8), (0.0, 0.5, 1.0), g.LEVELS))


def initial(like, e):
    return g.ref.startlaw((1 - e) * like + e / 16)


def stream(rng, net, k, wires, u, v, rate):
    old, g = draw(rng, wires, u, rate, 80)
    first = start(rng, old)
    p = evidence(net, k, z.execute(old, first, first.j), g)
    batches = []
    for mode in (u, v, v, u):
        dev, obs, bad = generate(rng, 16, wires, mode, rate)
        e = start(rng, dev)
        rec = z.execute(dev, e, e.j)
        batches.append((dev, obs, bad, rec, evidence(net, k, rec, obs)))
    return p, batches


def sample(rng, net, k, wires, u, v, rate):
    early, batches = stream(rng, net, k, wires, u, v, rate)
    return (
        early,
        np.vstack([b[-1] for b in batches]),
        np.concatenate([b[2] for b in batches]),
    )


def disjoint(rng, wires):
    train = g.links(rng)
    while np.array_equal(train, wires):
        train = g.links(rng)
    return train


def costs(data, param, aware):
    h, r, e = param
    state = np.stack([reset(initial(old, e if aware else 0), 35) for old, _, _ in data])
    likes = 16 * (1 - e) * np.stack([d[1] for d in data]) + e
    w = g.before.FAMILY
    a, b = g.before.rule((h, r), True)
    transition = a * ((1 - b) * w + b * np.eye(35))
    score = 0.0
    for row in likes.transpose(1, 0, 2):
        state = (1 - a) * state + state.sum(2)[:, :, None] * transition
        state *= row[:, None]
        mass = state.sum((1, 2))
        score -= np.log(mass).sum()
        state /= mass[:, None, None]
    return float(score)


def learn(rng, net, k, wires, rate):
    pool = [p for p in product(range(35), repeat=2) if p[0] != p[1] and p not in PATHS]
    train = disjoint(rng, wires)
    data = [
        sample(rng, net, k, train, *pool[i], rate)
        for i in rng.choice(len(pool), 24, replace=False)
    ]

    def pick(aware):
        vals = np.array([costs(data, t, aware) for t in GRID])
        h, r, e = GRID[vals.round(12).argmin()]
        return {"pair": (h, r), "eps": e, "aware": aware}

    return [pick(False), pick(True)]


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    net, rho = g.train(rng)
    k, wires = g.f.kernel(rho), g.links(rng)
    params = learn(rng, net, k, wires, rate)
    test = [sample(rng, net, k, wires, u, v, rate) for u, v in PATHS]
    rows = []
    for p in params:
        for use in (False, True):
            data = [(initial(a, p["eps"] if use else 0), l, y) for a, l, y in test]
            rows.append(grade(data, p["pair"], p["eps"]))
    return {"params": params, "rows": rows, "rate": rate}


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
        probs.extend(g.risk(pred, like, eps))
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


def study(seeds=SEEDS):
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
