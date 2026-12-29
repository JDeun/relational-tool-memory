"""A shared latent rule with local exceptions across eight instrument pairs."""

import json

import numpy as np
from rtm_repair_memodaydory_bronzefieldpipit import b, c, e, m, x, y
from rtm_repair_memodaydory_silverduskpipit import compile_actions, tree

SEEDS = range(155601001, 155601005)
RATES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)


def devices(seed, n, k, plan, bank):
    rng = np.random.default_rng(seed)
    tags = rng.random((8, n)) < 0.5
    redraw = m.schedule(rng, n, 8)
    exceptions = rng.random((8, n))
    if k == 4:
        kind = rng.random(n)
        base = redraw[-1]
        swap = (kind >= 0.4) & tags
        alone = (kind >= 0.8) | (exceptions < 0.2)
    else:
        rates = {8: (0.05, 0.05), 9: (0.12, 0.8)}.get(k, (0.05, 0.95))
        base = np.where((rng.random(n) < 0.5)[:, None], rates, rates[::-1])
        swap = tags.copy() if k in (2, 6, 7, 9) else np.zeros_like(tags)
        if k in (5, 6):
            swap[-1] ^= True
        alone = (exceptions < 0.3) if k == 7 else np.full_like(tags, k == 3)
    laws = np.where(
        alone[..., None], redraw[:8], np.where(swap[..., None], base[:, ::-1], base)
    )
    likes = []
    for i, delta in enumerate(laws):
        spec = b.Params(0.06, 0.82, delta, 0.18) if k == 9 else b.Params(delta=delta)
        t = b.Tool(rng, (n, 2), spec, 6 if i == 7 else 4)
        log, idx = c.execute(t, plan._replace(gain=plan.gain[:4]))
        assert t.calls == 4 * n
        state = bank[0][idx].reshape(n, 2, 3, 2).sum(-1)
        likes.append(m.a.evidence(state))
    return tags, np.stack(likes), t, idx, log


def local(likes, r, eta):
    return (1 - eta) * likes + eta * (likes @ r)[..., None]


def parts(likes, tags, r, eta):
    change = local(likes, r, eta)
    tail = np.where(tags[: len(likes), :, None], change[..., y.PERM], change)
    return r * change.prod(0), r * tail.prod(0), (likes @ r).prod(0)


def fit(seed, n=4096):
    p, w, plan, R, _ = y.d.train(seed, True)
    r = R.ravel()
    base = m.Model(p, w, plan, R, 1.0)
    model = y.Model(base, 0.0, None, None)
    bank = tree.build(model)
    tags, likes, *_ = devices(seed + 30000, n, 4, plan, bank)
    weights = []
    scores = []
    for eta in RATES:
        w, history = x.estimate(parts(likes, tags, r, eta))
        weights.append(w)
        scores.append(history[-1])
    best = int(np.argmax(scores))
    return y.Model(base, RATES[best], weights[best], weights[0]), bank, scores


def predict(model, tags, likes):
    r = model.base.prior.ravel()
    eta = model.eps

    def mix(v):
        return (1 - eta) * v + eta * r

    states = parts(likes, tags, r, eta)
    prob, _, fixed, mode = x.read(states, tags[-1], r, model.weight)
    old = x.read(parts(likes, tags, r, 0.0), tags[-1], r, model.old)[0]
    direct, _ = x.recurrent(local(likes, r, eta), tags, r, model.weight)
    err = float(np.max(abs(prob - direct)))
    assert err < 2e-12
    return (
        {
            "memory": mix(prob),
            "old": old,
            "fixed": mix(fixed),
            "mode": mix(mode),
            "fresh": np.broadcast_to(r, prob.shape),
        },
        mix(direct),
        err,
    )


def trial(seed, k, model, bank, n=4096):
    p, coef, plan, _, _ = model.base
    tags, likes, t, idx, log = devices(seed, n, k, plan, bank)
    priors, direct, err = predict(model, tags, likes[:-1])
    obs = c.symbol(*t.read(4))
    # Commit all possible last responses, separately for each control.
    choices = {
        key: compile_actions(
            idx, obs, prior, bank, t.coins[4][:, 0], t.coins[5][:, 0], "memory"
        )
        for key, prior in priors.items()
    }
    logs = {}
    vec = {}
    ix = np.arange(n)
    for key, (front, book) in choices.items():
        first = c.step(t, 4, front)
        follow = first.reply != first.b[ix, front]
        current = c.symbol(*t.read(5))
        pick = book[ix, 9 * follow + 3 * current[:, 0] + current[:, 1]].astype(np.intp)
        second = c.step(t, 5, pick)
        logs[key] = (first, second)
        vec[key] = e.moments(plan, (idx * 7 + first.digit) * 7 + second.digit)
    assert t.calls == (4 + 2 * len(choices)) * n
    sig = b.observe_target(t)
    xyz = {key: m.normalize(vec[key], w) for key, w in priors.items()}
    pred = {key: b.decode(z, sig) for key, z in xyz.items()}
    pred["direct"] = m.direct_vote(m.normalize(vec["memory"], direct), sig)
    pred["read"] = b.decode(m.normalize(vec["fresh"], priors["memory"]), sig)
    pred["request"] = b.decode(m.normalize(vec["memory"], priors["fresh"]), sig)
    i, j, z = xyz["memory"]
    total = p.low + p.high
    mean = np.full(n, total / 2)
    pred["removed"] = b.solo((mean, mean, mean**2), sig)
    pred["invert"] = b.decode(
        (total - i, total - j, total**2 - total * (i + j) + z), sig
    )
    val = b.residual(p, coef, (*log, *logs["memory"]), *t.read(6))
    pred["adapter"] = val > 0.5, val
    req = {
        key: [int(np.sum(z.selected != w.selected)) for z, w in zip(v, logs["memory"])]
        for key, v in logs.items()
    }
    return {"scores": m.scores(t, pred), "requests": req, "error": err}


def batch(s):
    model, bank, profile = fit(s)
    return {
        "eps": model.eps,
        "weights": model.weight.tolist(),
        "params": model.base.params,
        "prior": model.base.prior.tolist(),
        "profile": profile,
        "rows": [trial(s + 100 * j, k, model, bank) for j, k in enumerate(m.CASES)],
    }


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
