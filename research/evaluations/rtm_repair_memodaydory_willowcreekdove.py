"""Two decisions. A compact contraction and a separate expansion over observations."""

import json

import numpy as np
from rtm_repair_memodaydory_bronzefieldpipit import b, c, joint, m, scenario, y

SEEDS = range(154801001, 154801005)


def build(model):
    p = model.base.params
    k = np.zeros((7, 6, 6))
    for j in range(3):
        k[:, 2 * j : 2 * j + 2, 2 * j : 2 * j + 2] = c.kernel(p)[:, j]
    state = np.repeat(b.ALPHA / 2, 2)[None]
    for _ in range(4):
        state = (state @ k.transpose(1, 0, 2).reshape(6, 42)).reshape(-1, 6)
        state /= state.sum(1, keepdims=True)
    # A particular fifth observation is fixed. The sixth ranges over both mismatches.
    partial = k[[3, 4, 2]]
    partial[2] *= 1 - p.error
    ops = np.stack((k[:3], partial, k[:3] - partial), axis=1)
    rows = model.base.plan.latest
    no = rows[[3, 4, 2]]
    no[2] *= 1 - p.error
    table = (
        joint.features(rows[:3], no) * np.array([1, 1, 2])[:, None, None, None] / 192
    )
    return state, ops, table


def fifth(bank, idx, obs):
    state, ops, _table = bank
    # Axes: stream, target, unsplit or reply, latent channel
    return np.einsum("nai,narij->narj", state[idx], ops[obs])


def payoff(mat):
    def extra(a):
        return b.a.surplus(a[..., 1, 0], a[..., 0, 1], a[..., 1, 1])

    base = mat[..., :2, :2]
    mass = base[..., 0, 0]

    def score(a):
        return 4 / 9 * mass + (extra(a) + extra(base - a)) / 192**2

    return np.stack((score(mat[..., 2:, :2]), score(mat[..., :2, 2:])), axis=-1), mass


def compact(bank, idx, obs, prior):
    state = fifth(bank, idx, obs)
    # Transform the two axes separately. No normalized state may lose its path mass.
    rows = (state @ bank[2].transpose(1, 0, 2, 3).reshape(6, -1)).reshape(
        -1, 2, 3, 3, 4, 3
    )
    w = prior.reshape(-1, 3, 3) / np.outer(b.ALPHA, b.ALPHA)
    left = rows[:, 0] @ w[:, None, None]
    right = rows[:, 1].swapaxes(-1, -2)

    def branch(a, z):
        return payoff(a[:, :, :, None] @ z[:, :, None])

    ax, tx = branch(left[:, 1:], right[:, :1])
    ay, ty = branch(left[:, :1], right[:, 1:])
    path = np.stack((tx, ty), axis=1).reshape(-1, 2, 18)
    z = state[:, :, 0].reshape(-1, 2, 3, 2).sum(-1)
    den = np.einsum("ni,nij,nj->n", z[:, 0], w, z[:, 1])
    q = np.stack((ax, ay), axis=1).reshape(-1, 2, 18, 2)
    return q / den[:, None, None, None], path / den[:, None, None]


def values(q):
    fixed = q.sum(axis=2)
    adaptive = q.max(-1).sum(-1)
    return adaptive, fixed


def verify(q, path):
    adaptive, fixed = values(q)
    gain = adaptive - fixed.max(-1)
    d = q[..., 0] - q[..., 1]
    limit = np.minimum(np.maximum(d, 0).sum(-1), np.maximum(-d, 0).sum(-1))
    assert (
        np.min(q) > -2e-12 and np.min(path) >= 0 and np.max(q - path[..., None]) < 2e-12
    )
    assert np.min(gain) > -2e-12
    assert np.max(adaptive.max(1) - fixed.max((1, 2)) - gain.max(1)) < 2e-12
    return max(float(np.max(abs(path.sum(2) - 1))), float(np.max(abs(gain - limit))))


def enter(model, seed, k, n):
    tags, stream, hidden = scenario(seed, n, k)
    base = model.base
    _buf, addr = m.history(stream, base.plan)
    prior, _ = y.recurrent(
        m.likelihood(base.plan, addr), tags, base.prior.ravel(), model.weight, model.eps
    )
    t = next(stream)
    log, idx = c.execute(t, base.plan._replace(gain=base.plan.gain[:4]))
    obs = c.symbol(*t.read(4))
    assert t.calls == 4 * n
    return t, log, idx, obs, prior, hidden, addr


# Independent verification from the first four raw records, without prefix tables.
def advance(state, obs, p, resp=None):
    # resp 0 = output B, 1 = output opposite B, -1 = unqueried
    copy = np.where(obs == 0, 104.0, np.where(obs == 1, 88.0, 0.0))
    other = np.where(obs == 0, 59.0, np.where(obs == 1, 43.0, 45.0))
    if resp is not None:
        copy = copy * np.where(resp < 0, 1.0, np.where(resp == 1, 1 - p.error, p.error))
        other = other * np.where(
            resp < 0, 1.0, np.where(resp == 1, p.error, 1 - p.error)
        )
    d = np.array([p.delta, 0.5, 1 - p.delta])
    lo = state[..., 0] * (copy * p.low + other * (1 - p.low))[..., None] / 192
    hi = state[..., 1] * (copy * p.high + other * (1 - p.high))[..., None] / 192
    return np.stack(((1 - d) * lo + d * hi, d * lo + (1 - d) * hi), axis=-1)


def replay(log, p):
    s = np.broadcast_to(b.ALPHA[:, None] / 2, (*log[0].a.shape, 3, 2)).copy()
    for a, z, which, v, _ in log:
        reply = np.full(z.shape, -1)
        ix = np.arange(len(z)), which
        reply[ix] = v != z[ix]
        s = advance(s, np.where(a == z, a, 2), p, reply)
        s /= s.sum((-1, -2), keepdims=True)
    return s


def final_rows(state, p):
    # Each entry describes one of the 4 ordered signals and 2 terminal labels.
    out = []
    for a, z in [(0, 0), (1, 1), (0, 1), (1, 0)]:
        for h in (0, 1):
            hits = (1 if h else 2) * (5 if a == h else 3)
            u = hits * (5 if z == h else 3) / 192
            v = hits * 8 * (a == z) / 192
            out.append(
                state[..., 0] * (u + (v - u) * p.low)
                + state[..., 1] * (u + (v - u) * p.high)
            )
    return np.stack(out, axis=-2)


def expanded(log, obs, prior, p):
    state = replay(log, p)
    w = prior.reshape(-1, 3, 3) / (b.ALPHA[:, None] * b.ALPHA)
    answer = np.empty((len(obs), 2, 2, 4, 4, 2))
    path = np.empty(answer.shape[:-1])
    syms = np.array([0, 1, 2, 2])
    for i in range(2):
        for r in range(2):
            current = advance(state, obs, p, np.where(np.arange(2) == i, r, -1))
            for j in range(2):
                total = 0.0
                for u in range(2):
                    next_state = advance(
                        current[:, :, None],
                        syms,
                        p,
                        np.where(np.arange(2)[:, None] == j, u, -1),
                    )
                    rows = final_rows(next_state, p)
                    mat = (rows[:, 0] @ w[:, None])[:, :, None] @ rows[
                        :, 1, None
                    ].swapaxes(-1, -2)
                    total = total + mat.reshape(-1, 4, 4, 4, 2, 4, 2).max(
                        axis=(-1, -3)
                    ).sum((-1, -2))
                    if j == 0:
                        if u == 0:
                            path[:, i, r] = 0
                        path[:, i, r] += mat.sum((-1, -2))
                answer[:, i, r, :, :, j] = total

    def merge(t):
        both = np.column_stack((np.eye(3), np.eye(3)[:, 2]))
        return np.einsum("ix,narxy...,jy->narij...", both, t, both)

    den = path[:, 0].sum((1, 2, 3))
    return merge(answer).reshape(-1, 2, 18, 2) / den[:, None, None, None], merge(
        path
    ).reshape(-1, 2, 18) / den[:, None, None]


def enumerate_last(q):
    bits = (np.arange(1 << 18)[:, None] >> np.arange(18)) & 1
    best = np.max(q[:, 0].sum() + bits @ (q[:, 1] - q[:, 0]))
    return abs(best - q.max(1).sum())


def trial(s, k, model, bank, n=64):
    t, log, idx, obs, prior, _, _ = enter(model, s, k, n)
    q, z = compact(bank, idx, obs, prior)
    ref, v = expanded(log, obs, prior, model.base.params)
    a, f = values(q)
    r, g = values(ref)
    err = max(
        verify(q, z),
        verify(ref, v),
        np.max(abs(q - ref)),
        np.max(abs(z - v)),
        np.max(abs(a - r)),
        np.max(abs(f - g)),
    )
    assert err < 2e-12
    coin = t.coins[4][:, 0]
    np.testing.assert_array_equal(b.choose(a, coin), b.choose(r, coin))
    inc = a.max(1) - f.max((1, 2))
    return [
        float(err),
        int((inc > 1.0e-14).sum()),
        float(inc.sum()),
        float(inc.max()),
        int((abs(a[:, 0] - a[:, 1]) <= 1.0e-14).sum()),
    ]


def study(seeds):
    out = []
    for s in seeds:
        model, _, _ = y.fit(s, False)
        bank = build(model)
        out.append([trial(s + i * 100, k, model, bank) for i, k in enumerate(m.CASES)])
    return out


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
