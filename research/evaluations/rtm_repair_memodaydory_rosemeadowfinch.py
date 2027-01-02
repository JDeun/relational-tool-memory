"""How much does observing a copy tell us about cross-device alignment?"""

import json

import numpy as np
import rtm_repair_memodaydory_hazelgrovesnipe as z
from rtm_repair_memodaydory_hazelgrovesnipe import b, c, e, m, tree, y

SEEDS = range(156201001, 156201005)


def tables():
    p = b.Params()
    plan = e.build(p)
    bank = tree.build(y.Model(m.Model(p, None, plan, None, 1.0), 0.0, None, None))
    lookup = bank[0].reshape(-1, 3, 2).sum(-1) / b.ALPHA
    return plan, lookup


def copy_likelihood(events):
    # Given C, observations and responses provide no further transition information.
    d = np.array([0.05, 0.5, 0.95])
    mass = np.ones((*events[0].shape, 3))
    high = np.full_like(mass, 0.5)
    for event in events:
        lo = np.where(event, 0.1, 0.9)[..., None]
        hi = 1 - lo
        den = lo * (1 - high) + hi * high
        mass *= den
        high = d + (1 - 2 * d) * high * hi / den
    return (mass[:, 0, :, None] * mass[:, 1, None, :]).reshape(8, -1, 9)


def conditional(likes, tags, r, eps):
    rows, _ = z.session(likes, tags, r, eps)
    return np.einsum("nki,ni->nk", rows, likes[7])


def compare(obs, mode):
    w = obs.prod(0)
    pos, neg, mixed, alone = w.T
    a, b = ((pos, neg), ((pos + neg) / 2, mixed), (mixed, alone))[mode]
    return np.maximum(a, b) / (a + b)


def trial(seed, k, plan, table, n=2048):
    mode, case = divmod(k - 1, 3)
    eps = 0.1 if case == 1 else 0.0
    r = (
        np.array([0.25, 0, 0.125, 0, 0.25, 0, 0.125, 0, 0.25])
        if case != 2
        else np.array([0, 0, 0.5, 0, 0, 0, 0.5, 0, 0])
    )
    rng = np.random.default_rng(seed)
    group = rng.integers(2, size=n)
    stable = rng.integers(2, size=n)
    role = (
        group
        if mode == 0
        else np.where(group == 0, stable, 2)
        if mode == 1
        else group + 2
    )
    tags = rng.random((6, 8, n)) < 0.5
    interventions = []
    for j in range(6):
        common = z.draw(rng, n) if case != 2 else z.POOL[rng.integers(3, 5, n)]
        swap = tags[j] ^ (rng.random((8, n)) < eps)
        swap[-1] ^= (role == 1) | ((role == 2) & (rng.random(n) < 0.5))
        delta = np.where(swap[..., None], common[None, :, ::-1], common[None])
        redraw = z.draw(rng, n) if case != 2 else z.POOL[rng.integers(3, 5, n)]
        delta[7] = np.where((role == 3)[:, None], redraw, delta[7])
        t = b.Tool(rng, (8 * n, 2), b.Params(delta=delta.reshape(-1, 2)), 4)
        log, idx = c.execute(t, plan._replace(gain=plan.gain[:4]))
        assert t.calls == 32 * n
        interventions.append((t, log, idx))
    # Evaluation only, once all real interventions are locked.
    out = []
    for j, (t, log, idx) in enumerate(interventions):
        likes = [
            z.evidence(table, k).reshape(8, n, 9) for k in (c.address(log, True), idx)
        ]
        likes.append(copy_likelihood(t._c[:4]))
        out.append([conditional(a, tags[j], r, eps) for a in likes])
    records = []
    for depth in (1, 2, 4, 6):
        values = np.stack(
            [compare(u, mode) for u in np.stack(out[:depth]).transpose(1, 0, 2, 3)]
        )
        if (mode == 1 and depth == 1) or (mode == 2 and case == 2):
            assert np.max(abs(values - 0.5)) < 2.0e-12
        diff = np.diff(values, axis=0)
        assert values.min() >= 0.5 - 1e-13 and values.max() <= 1 + 1e-13
        records.append(
            [values.sum(1).tolist(), diff.sum(1).tolist(), (diff**2).sum(1).tolist()]
        )
    return records


def study(seeds):
    plan, table = tables()
    return [
        [trial(s + j * 100, k, plan, table) for j, k in enumerate(m.CASES)]
        for s in seeds
    ]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
