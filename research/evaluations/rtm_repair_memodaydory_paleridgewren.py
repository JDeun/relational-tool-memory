"""Paired live interventions, holding the number of calls and prefix fixed."""

import json

import numpy as np
import rtm_repair_memodaydory_willowcreekdove as v
from rtm_repair_memodaydory_bronzefieldpipit import b, c, e, joint, m, y

SEEDS = range(155001001, 155001005)
N = 8192


def plans(bank, idx, obs, prior, coins):
    adapt = []
    fixed = []
    for first in range(0, len(idx), 512):
        s = slice(first, first + 512)
        q, _t = v.compact(bank, idx[s], obs[s], prior[s])
        a, f = v.values(q)
        adapt.append(a)
        fixed.append(f)
    a = np.concatenate(adapt)
    f = np.concatenate(fixed)
    front = b.choose(a, coins[4][:, 0])
    pre = b.choose(f.max(2), coins[4][:, 0])
    last = b.choose(f[np.arange(len(f)), pre], coins[5][:, 0])
    return front, pre, last, a, f


def act(t, i, which, mode):
    if mode not in ("passive", "coin"):
        return c.step(t, i, which)
    a, z = t.read(i)
    ix = np.arange(len(which)), which
    opposite = t.coins[i][:, 1] if mode == "coin" else np.zeros(len(which), bool)
    reply = t.do(i, z[ix] ^ opposite, which)
    digit = c.symbol(a, z)
    digit[ix] += np.where(opposite & (digit[ix] != 2), 3 + 2 * (reply != z[ix]), 0)
    return c.Entry(a, z, which, reply, digit)


def final(t, plan, prior, idx, p, mode, locked):
    obs = c.symbol(*t.read(5))
    coin = t.coins[5][:, 0]
    if mode == "fixed":
        return locked
    if mode in ("variance", "endvar"):
        return c.choose(plan.gain[5], idx, obs, coin, "best")
    if mode == "random":
        return coin.astype(np.intp)
    return joint.select(b.ending(plan, idx, obs, p), prior, obs, coin)[0]


def execute(t, plan, p, prior, idx, choices, last):
    logs = {}
    addresses = {}
    for key, which in choices.items():
        first = act(t, 4, which, key)
        addr = 7 * idx + first.digit
        pick = final(t, plan, prior, addr, p, key, last)
        second = act(t, 5, pick, key)
        logs[key] = (first, second)
        addresses[key] = 7 * addr + second.digit
    assert t.calls == (4 + 2 * len(choices)) * len(idx)
    return logs, addresses


def trial(seed, k, model, bank, n=N):
    p, coef, plan, r, _ = model.base
    tags, stream, hidden = v.scenario(seed, n, k)
    buf, archive = m.history(stream, plan)
    prior, _ = y.recurrent(
        m.likelihood(plan, archive), tags, r.ravel(), model.weight, model.eps
    )
    t = next(stream)
    log, idx = c.execute(t, plan._replace(gain=plan.gain[:4]))
    obs = c.symbol(*t.read(4))
    front, pre, last, a, f = plans(bank, idx, obs, prior, t.coins)
    variance = c.choose(plan.gain[4], idx, obs, t.coins[4][:, 0], "best")
    choices = {
        "memory": front,
        "fixed": pre,
        "late": pre,
        "short": variance,
        "endvar": front,
        "variance": variance,
        "random": t.coins[4][:, 0].astype(np.intp),
        "passive": front,
        "coin": front,
    }
    logs, addresses = execute(t, plan, p, prior, idx, choices, last)
    sig = b.observe_target(t)
    vec = {key: e.moments(plan, adr) for key, adr in addresses.items()}
    xyz = {key: m.normalize(z, prior) for key, z in vec.items()}
    pred = {key: b.decode(z, sig) for key, z in xyz.items()}
    pred["direct"] = m.direct_vote(xyz["memory"], sig)
    pred["fresh"] = b.decode(m.normalize(vec["memory"], r.ravel()), sig)
    raw = np.stack([c.address(y.u.unpack(h), True) for h in buf])
    reduced, _ = y.recurrent(
        m.likelihood(plan, raw), tags, r.ravel(), model.weight, model.eps
    )
    whole = (*log, *logs["memory"])
    cur = e.moments(plan, c.address(whole, True))
    pred["ignored"] = b.decode(m.normalize(cur, reduced), sig)
    i, j, z = xyz["memory"]
    s = p.low + p.high
    mean = np.full(n, s / 2)
    pred["invert"] = b.decode((s - i, s - j, s * s - s * (i + j) + z), sig)
    pred["removed"] = b.solo((mean, mean, mean**2), sig)
    prob = b.residual(p, coef, whole, *t.read(6))
    pred["adapter"] = (prob > 0.5, prob)
    # Evaluation starts after the complete policy decisions and predictions.
    truth = (np.sign(hidden - 0.5) + 1).astype(int)
    target = 3 * truth[:, 0] + truth[:, 1]
    ids = {key: (prior * m.a.evidence(z)).argmax(1) == target for key, z in vec.items()}
    rule = {
        key: [
            int(g.sum()),
            int((ids["memory"] & ~g).sum()),
            int((~ids["memory"] & g).sum()),
        ]
        for key, g in ids.items()
    }
    req = {
        key: [
            int((x.selected != u.selected).sum()) for x, u in zip(rows, logs["memory"])
        ]
        for key, rows in logs.items()
    }
    gain = a.max(1) - f.max((1, 2))
    return {
        "scores": m.scores(t, pred),
        "requests": req,
        "rules": rule,
        "gain": float(gain.sum()),
        "positive": int((gain > 1e-14).sum()),
    }


def batch(s):
    model, _, _ = y.fit(s)
    bank = v.build(model)
    return {
        "eps": model.eps,
        "weights": model.weight.tolist(),
        "params": model.base.params,
        "prior": model.base.prior.tolist(),
        "rows": [trial(s + 100 * i, k, model, bank) for i, k in enumerate(m.CASES)],
    }


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
