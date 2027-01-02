"""Test vertex agreements at reachable histories, controlling tie resolution."""

import json

import numpy as np
from rtm_repair_memodaydory_hazelgrovesnipe import joint
from rtm_repair_memodaydory_rosemeadowfinch import b, c, tables, z

SEEDS = range(157001001, 157001005)
PI = np.array([0.35, 0.30, 0.15, 0.20])
BASE = np.array([0.25, 0, 0.125, 0, 0.25, 0, 0.125, 0, 0.25])
PAIR = np.array([0, 0, 0.5, 0, 0, 0, 0.5, 0, 0])
GRID = (
    np.array(
        [
            (i, j, 4 - i - j)
            for i in range(5)
            for j in range(5 - i)
            if max(i, j, 4 - i - j) < 4
        ]
    )
    / 4
)
ENV = ((0.25, 0.075), (0.65, 0.025))


def generate(seed, n, env, change=False):
    rng = np.random.default_rng(seed)
    lam, eps = env
    prior = (1 - lam) * BASE + lam * PAIR
    laws = np.array([[x, y] for x in (0.05, 0.5, 0.95) for y in (0.05, 0.5, 0.95)])
    shared = laws[rng.choice(9, (7, 1, n), p=prior)]
    redraw = laws[rng.choice(9, (7, n), p=prior)]
    role = rng.choice(4, n, p=PI)
    roles = np.broadcast_to(role, (7, n)).copy()
    if change:
        roles[-1] = rng.choice(4, n, p=PI)
    tags = rng.random((7, 8, n)) < 0.5
    flip = tags ^ (rng.random(tags.shape) < eps)
    flip[:, -1] ^= (roles == 1) | ((roles == 2) & (rng.random((7, n)) < 0.5))
    rules = np.where(flip[..., None], shared[..., ::-1], shared)
    rules[:, 7] = np.where((roles == 3)[..., None], redraw, rules[:, 7])
    return z.generate(rng, rules, tags), prior


def vertices(table, idx, tags, prior, eps):
    factors, states, _ = z.records(z.evidence(table, idx), tags, prior, eps)
    weights = z.normalize(PI * factors.prod(0))
    return states[:, [0, 1, 3]], z.prior(weights, states)


def mix(roles, weights):
    return np.einsum("nki,k->ni", roles, weights)


def gap(end, obs, prob):
    g = joint.gains(end, prob, obs)
    return g[:, 1] - g[:, 0]


def choice(d, coin):
    return np.where(np.abs(d) <= 1.0e-14, coin, d > 0)


def literal(end, obs, prob, mask):
    sel = tuple(x[mask] for x in end)
    g = joint.expanded(sel, prob[mask])
    return float(np.max(abs(g - joint.gains(sel, prob[mask], obs[mask]))))


def search(end, obs, coin, roles, actual):
    g = np.column_stack([gap(end, obs, p) for p in roles.transpose(1, 0, 2)])
    agree = np.all(choice(g, coin[:, None]) == choice(g[:, 0], coin)[:, None], axis=1)
    strict = agree & (np.min(abs(g), axis=1) > 1.0e-10)
    sample = np.arange(len(obs)) < 32
    masks = []
    stricts = []
    priors = [mix(roles, w) for w in GRID] + [actual]
    for p in priors:
        d = gap(end, obs, p)
        wrong = agree & (choice(g[:, 0], coin) != choice(d, coin))
        masks.append(wrong)
        stricts.append(wrong & strict & (abs(d) > 1.0e-10))
    idx = sample | np.any(masks, axis=0)
    err = max(literal(end, obs, p, idx) for p in [*roles.transpose(1, 0, 2), *priors])
    assert err < 2.0e-12

    def counts(ms):
        return [int(np.any(ms[:-1], axis=0).sum()), int(ms[-1].sum())]

    return [
        len(obs),
        int(agree.sum()),
        int(strict.sum()),
        *counts(masks),
        *counts(stricts),
        int(idx.sum()),
        err,
    ]


def trial(seed, env, plan, table, n=4096):
    (tags, stream), r = generate(seed, n, env)
    _, addr = z.history(stream, plan, n)
    roles, actual = vertices(table, addr, tags, r, env[1])
    t = next(stream)
    _, idx = b.prefix(t, plan)
    obs = c.symbol(*t.read(5))
    end = b.ending(plan, idx, obs, b.Params())
    assert t.calls == 5 * n
    return search(end, obs, t.coins[5][:, 0], roles, actual)


def study(seeds):
    plan, lookup = tables()
    return [
        [trial(s + 100 * i, env, plan, lookup) for i, env in enumerate(ENV)]
        for s in seeds
    ]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
