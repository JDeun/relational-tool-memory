"""Use new interventions to test when to trust past or context-dependent transitions."""

import json

import numpy as np
import rtm_repair_memodaydory_coppermeadowchat as bank
import rtm_repair_memodaydory_pineduskfinch as m
import rtm_repair_memodaydory_snowridgechat as l
from rtm_repair_memodaydory_coppermeadowchat import p, r, screening
from rtm_repair_memodaydory_pineduskfinch import a, d
from rtm_repair_memodaydory_willowdawntern import stream, swap, wiring

SEEDS = range(201901001, 201901005)


def site(seed, k, regime=None, strength=0.74, mix=0.57):
    R, law = m.observed(seed + 12000, k, 32, 0.16)
    F = np.random.default_rng(seed + 19000).choice(
        [False, True], size=(*R.shape[:2], 6)
    )
    size = F.size // 6
    rank = (l.ranks(R).ravel() + 0.5) / size
    regime = (seed - 1 + k) % 4 if regime is None else regime
    key, proxy = wiring(seed)
    j = stream(seed, 7).choice([r for r in range(6) if r not in (key, proxy)])
    rev = (
        ((rank > 0.19) & (rank < 0.54))
        if regime == 1
        else ((np.arange(size) % 2) == 1 if regime == 2 else np.zeros(size, bool))
    )

    def signal(bits, row):
        x = 1.0 - 2.0 * bits
        mix0 = mix * x[:, key] + (1.0 - mix) * x[:, proxy] * x[:, j]
        if regime == 0:
            return 0.78 * x[:, key]
        return (
            np.ones(len(row))
            if regime == 3
            else (1.0 - 2.0 * rev[row]) * strength * mix0
        )

    base = law.reshape(size, -1)
    inv = swap(law).reshape(size, -1)

    def dist(bits, row):
        q = (1.0 - signal(bits, row)[:, None]) * 0.5
        return base[row] + q * (inv[row] - base[row])

    labels = np.argsort(-R.reshape(size, -1), axis=-1, kind="stable")[:, :2]
    draw = stream(seed, 8)

    def ask(bits, row):
        prob = dist(bits, row)
        u = draw.random(len(bits))
        col = (prob.cumsum(1) < u[:, None]).sum(1)
        return (col == labels[row, 0]).astype(int) - (col == labels[row, 1]).astype(int)

    def score(estimate):
        truth = signal(F.reshape(-1, 6), np.arange(size))
        return [int(regime == r) for r in range(4)] + [
            int((np.sign(estimate) != np.sign(truth)).sum()),
            size,
            int(np.rint(1e6 * np.square(estimate - truth).sum())),
        ]

    return R, F, dist(F.reshape(-1, 6), np.arange(size)).reshape(R.shape), ask, score


def state(R, obs, top=6, strength=0.8, choose=screening):
    cols = np.sort(choose(R, obs, top))
    X, order, take, pos = r.data(R, obs)
    mask = np.r_[0, cols]
    a0, b0 = np.where(~np.eye(top, dtype=bool))
    U = np.repeat(cols[a0], 2)
    V = np.repeat(cols[b0], 2)
    W = np.tile([1, -1], len(a0))
    prior = np.r_[1.0, np.full(top, 1 / top), np.full(len(U), 1 / len(U))] / 3
    gain = strength * take
    x = np.arctanh(gain)
    y = np.arctanh(0.4 * gain)
    w = np.log1p(-(gain**2)) * 0.5
    u = np.log1p(-((0.4 * gain) ** 2)) * 0.5
    terms = np.column_stack((x, (x + y) * 0.5, (x - y) * 0.5))
    entries = terms[:, :, None] * X[:, None, :]
    sums = np.zeros((len(order), 3, 22))
    np.add.at(sums, pos, entries)
    delta = np.column_stack(
        [sums[:, 0, :][:, mask], sums[:, 1, :][:, U] + sums[:, 2, :][:, V] * W]
    )
    gram = X.T @ (((w - u) * 0.5)[:, None] * X)
    offset = (
        np.log(prior)
        + np.r_[np.full(len(mask), w.sum()), (w + u).sum() * 0.5 + W * gram[U, V]]
    )
    weight = np.exp(offset - offset.max())
    post = r.belief(delta, weight / weight.sum(), 1.25 / len(order))
    signed = post[:, 0] - post[:, 1]
    old = np.eye(22)
    beta = np.vstack([old[mask], 0.7 * old[U] + (0.3 * W[:, None]) * old[V]])
    gate = np.empty((len(order), 22))
    gate[order] = strength * signed @ beta
    return gate


def hypotheses(R, obs, col):
    size = R.shape[0] * R.shape[1]
    flip = 1.0 - 2.0 * (np.arange(size) % 2)
    mask = np.eye(22)
    same = np.broadcast_to(mask[1 + col], (size, 22))
    identity = np.broadcast_to(mask[0], (size, 22))
    main = state(R, obs)
    X, row, y = obs
    ctx = state(R, (X, row, y * flip[row])) * flip[:, None]
    return np.stack((0.8 * same, 0.4 * same, -0.8 * same, 0.94 * identity, main, ctx))


def weigh(R, H, obs):
    X, _, take, _ = r.data(R, obs)
    z = np.einsum("mni,ni->mn", H[:, obs[1]], X)
    log = np.log1p(take[None, :] * z).sum(1)
    w = np.exp(log - log.max())
    return w / w.sum()


def project(H, F, w):
    return np.einsum("m,mni,ni->n", w, H, p.design(F.reshape(-1, 6)))


def inspect(R, F, obs, col):
    H = hypotheses(R, tuple(t[:192] for t in obs), col)
    first = weigh(R, H, tuple(t[192:288] for t in obs))
    full = weigh(R, H, tuple(t[192:] for t in obs))
    use = first.max() < 0.96
    w = full if use else first
    return project(H, F, w), project(H, F, full), project(H, F, first), w, first, use


def prepare(seed, k, history):
    R, F, law, ask, score = site(seed, k)
    obs = p.collect(seed, R, ask)
    z, full, prefix, w, first, use = inspect(R, F, obs, history[0])
    other = bank.fit(R, F, obs)
    bundle, info, audit = p.pack(R, F, law, history, score, z, full, other)
    L, H = p.branches(R, history)
    bundle[-1].update(reference=p.route(L, H, prefix))
    info["probe"][1] = 384 if use else 288
    info["trust"] = [int(w.argmax() == j) for j in range(6)] + [
        int(use),
        int(first.argmax() != w.argmax()),
        round(1e6 * w[0]),
    ]
    return bundle, info, audit


def trial(seed, k, trained, n=256):
    return p.i.study_one(seed, k, trained, n, prepare, 0.45)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
