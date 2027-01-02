"""A target's past role changes how the next probe reads seven present peers."""

import json
from typing import NamedTuple

import numpy as np
from rtm_repair_memodaydory_bronzefieldpipit import b, c, e, joint, m, u, y
from rtm_repair_memodaydory_twilightheathjay import tree

SEEDS = range(156001001, 156001005)
GRID = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5)
WEIGHTS = (0.45, 0.25, 0.1, 0.2)
POOL = np.array([[0.05, 0.05], [0.5, 0.5], [0.95, 0.95], [0.05, 0.95], [0.95, 0.05]])
N = 2048


class Model(NamedTuple):
    base: object
    lookup: np.ndarray
    eps: float
    weight: np.ndarray
    old: np.ndarray


def draw(rng, size):
    return POOL[rng.choice(5, size=size, p=(0.25, 0.25, 0.25, 0.125, 0.125))]


def scenarios(seed, n, k):
    rng = np.random.default_rng(seed)
    roles = rng.choice(4, n, p=WEIGHTS)
    if k <= 4:
        roles.fill(k - 1)
    if k in (5, 6):
        roles.fill(k - 5)
    tags = rng.random((7, 8, n)) < 0.5
    common = draw(rng, (7, 1, n))
    swap = tags ^ (rng.random(tags.shape) < (0.3 if k == 8 else 0.1 if k >= 7 else 0.0))
    if k == 9:
        now = rng.choice(4, n, p=WEIGHTS)
    elif k in (5, 6):
        now = 1 - roles
    else:
        now = roles
    parts = np.concatenate((np.broadcast_to(roles, (6, n)), now[None]))
    swap[:, 7] ^= (parts == 1) | ((parts == 2) & (rng.random((7, n)) < 0.5))
    laws = np.where(swap[..., None], common[..., ::-1], common)
    laws[:, 7] = np.where((parts == 3)[..., None], draw(rng, (7, n)), laws[:, 7])
    return generate(rng, laws, tags), now, laws[-1, 7]


def generate(rng, laws, tags):
    n = tags.shape[-1]

    def stream():
        for j, data in enumerate(laws):
            delta = data[: 7 if j == 6 else 8].reshape(-1, 2)
            yield b.Tool(rng, delta.shape, b.Params(delta=delta), 4)
        yield b.Tool(rng, (n, 2), b.Params(delta=laws[-1, -1]), 6)

    return tags, stream()


def history(stream, plan, n):
    # The target at time 7 is intentionally absent, even while fitting its prior.
    buf = np.zeros((7, 8, 4, n), dtype=np.uint8)
    addr = np.zeros((7, 8, n, 2), dtype=np.int32)
    small = plan._replace(gain=plan.gain[:4])
    for j in range(7):
        size = 7 if j == 6 else 8
        t = next(stream)
        log, idx = c.execute(t, small)
        assert t.calls == 4 * n * size
        buf[j, :size] = u.pack(log).reshape(4, size, n).transpose(1, 0, 2)
        addr[j, :size] = idx.reshape(size, n, 2)
    return buf, addr


def evidence(table, addr):
    state = table[addr]
    return (state[..., 0, :, None] * state[..., 1, None, :]).reshape(
        *addr.shape[:-1], 9
    )


def exchange(like, tag):
    return np.where(tag[..., None], like[..., y.PERM], like)


def session(like, tags, r, eps):
    peer = exchange(like[:7], tags[:7])
    z = r * y.mix(peer, eps).prod(0)
    mass = z.sum(1)
    fixed = exchange(y.mix(z / mass[:, None], eps), tags[-1])
    flipped = fixed[:, y.PERM]
    return np.stack(
        (fixed, flipped, (fixed + flipped) / 2, np.broadcast_to(r, fixed.shape)), 1
    ), mass


def records(likes, tags, r, eps):
    rows = []
    log = 0.0
    for j in range(7):
        priors, mass = session(likes[j], tags[j], r, eps)
        log = log + np.log(mass)
        if j < 6:
            rows.append(np.einsum("nki,ni->nk", priors, likes[j, 7]))
    return np.stack(rows), priors, log


def em(likelihood):
    w = np.full(4, 0.25)
    for _ in range(32):
        z = likelihood * w
        w = 1 + (z / z.sum(1, keepdims=True)).sum(0)
        w /= w.sum()
    return w, float(np.log(likelihood @ w).sum() + np.log(w).sum())


def learn(likes, tags, r, current):
    weights = []
    scores = []
    for ep in GRID:
        obs, priors, log = records(likes, tags, r, ep)
        last = np.einsum("nki,ni->nk", priors, current)
        w, score = em(obs.prod(0) * last)
        scores.append(float(score + log.sum()))
        weights.append(w)
    best = int(np.argmax(scores))
    return GRID[best], weights[best], weights[0], scores


def train(s, adapter=True, n=2048):
    p, coef, plan, R, _ = y.d.train(s, adapter)
    base = m.Model(p, coef, plan, R, 1.0)
    bank = tree.build(y.Model(base, 0, None, None))
    lookup = bank[0].reshape(-1, 3, 2).sum(-1) / b.ALPHA
    (tags, stream), _, _ = scenarios(s + 30000, n, 7)
    _, idx = history(stream, plan, n)
    t = next(stream)
    _, end = c.execute(t, plan._replace(gain=plan.gain[:4]))
    eps, w, old, profile = learn(
        evidence(lookup, idx), tags, R.ravel(), evidence(lookup, end)
    )
    return Model(base, lookup, eps, w, old), profile


def normalize(z):
    return z / z.sum(-1, keepdims=True)


def prior(weight, values):
    return np.einsum("nk,nki->ni", weight, values)


def infer(model, likes, tags, new=False):
    r = model.base.prior.ravel()
    past, rows, _ = records(likes, tags, r, model.eps)
    w = np.broadcast_to(model.weight, past.shape[1:])
    if not new:
        for col in past:
            w = normalize(w * col)
    direct = normalize(model.weight * past.prod(0)) if not new else w
    err = float(np.max(abs(w - direct)))
    assert err <= 2e-12
    raw, exact, _ = records(likes, tags, r, 0.0)
    old = (
        normalize(model.old * raw.prod(0))
        if not new
        else np.broadcast_to(model.old, w.shape)
    )
    return (
        {
            "memory": prior(w, rows),
            "direct": prior(direct, rows),
            "old": prior(old, exact),
            "current": prior(np.broadcast_to(model.weight, w.shape), rows),
            "fixed": rows[:, 0],
            "reverse": rows[:, 1],
            "random": rows[:, 2],
            "fresh": rows[:, 3],
        },
        w,
        err,
    )


def action(t, idx, obs, p, plan, prior):
    return joint.select(b.ending(plan, idx, obs, p), prior, obs, t.coins[5][:, 0])[0]


def last(t, pick, mode):
    if mode == "active":
        return c.step(t, 5, pick)
    a, z = t.read(5)
    ix = np.arange(len(z)), pick
    opp = t.coins[5][:, 1] if mode == "coin" else np.zeros(len(z), bool)
    reply = t.do(5, z[ix] ^ opp, pick)
    digit = c.symbol(a, z)
    digit[ix] += np.where(opp & (digit[ix] != 2), 3 + 2 * (reply != z[ix]), 0)
    return c.Entry(a, z, pick, reply, digit)


def execute(t, model, priors, buf, idx, tags, new):
    p, coef, plan, _R, _ = model.base
    log, addr = b.prefix(t, plan)
    obs = c.symbol(*t.read(5))
    picks = {k: action(t, addr, obs, p, plan, w) for k, w in priors.items()}
    np.testing.assert_array_equal(picks["memory"], picks["direct"])
    picks.update(passive=picks["memory"], coin=picks["memory"])
    rows = {
        k: last(t, v, k if k in ("passive", "coin") else "active")
        for k, v in picks.items()
    }
    assert t.calls == (5 + len(picks)) * len(addr)
    read = {k: e.moments(plan, addr * 7 + row.digit) for k, row in rows.items()}
    xyz = {k: m.normalize(z, priors.get(k, priors["memory"])) for k, z in read.items()}
    sig = b.observe_target(t)
    pred = {
        k: (m.direct_vote if k == "direct" else b.decode)(z, sig)
        for k, z in xyz.items()
    }
    pred["request"] = b.decode(m.normalize(read["memory"], priors["current"]), sig)
    pred["read"] = b.decode(m.normalize(read["current"], priors["memory"]), sig)
    full = (*log, rows["memory"])
    no = c.address(u.unpack(buf.transpose(2, 0, 1, 3).reshape(4, -1)), True).reshape(
        idx.shape
    )
    blank, _, _ = infer(model, evidence(model.lookup, no), tags, new)
    pred["ignored"] = b.decode(
        m.normalize(e.moments(plan, c.address(full, True)), blank["memory"]), sig
    )
    i, j, z = xyz["memory"]
    s = p.low + p.high
    mean = np.full(len(i), s / 2)
    pred.update(
        invert=b.decode((s - i, s - j, s * s - s * (i + j) + z), sig),
        removed=b.solo((mean, mean, mean**2), sig),
    )
    if coef is not None:
        prob = b.residual(p, coef, full, *t.read(6))
        pred["adapter"] = prob > 0.5, prob
    physical = {
        k: (priors.get(k, priors["memory"]) * m.a.evidence(z)).argmax(1)
        for k, z in read.items()
    }
    return pred, picks, physical


def trial(seed, k, model, n=N):
    (tags, stream), roles, delta = scenarios(seed, n, k)
    buf, idx = history(stream, model.base.plan, n)
    priors, weight, err = infer(model, evidence(model.lookup, idx), tags, k == 9)
    t = next(stream)
    pred, picks, physical = execute(t, model, priors, buf, idx, tags, k == 9)
    truth = (np.sign(delta - 0.5) + 1).astype(int)
    target = 3 * truth[:, 0] + truth[:, 1]
    correct = weight.argmax(1) == roles
    ref = model.weight.argmax() == roles
    return {
        "scores": m.scores(t, pred),
        "requests": {k: int((v != picks["memory"]).sum()) for k, v in picks.items()},
        "roles": [int(correct.sum()), int(ref.sum())],
        "rules": {k: int((v == target).sum()) for k, v in physical.items()},
        "error": err,
    }


def batch(s):
    model, profile = train(s)
    return {
        "eps": model.eps,
        "weights": model.weight.tolist(),
        "old": model.old.tolist(),
        "profile": profile,
        "params": model.base.params,
        "prior": model.base.prior.tolist(),
        "rows": [trial(s + i * 100, k, model) for i, k in enumerate(m.CASES)],
    }


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
