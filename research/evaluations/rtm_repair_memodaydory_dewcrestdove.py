"""Fit the unordered pair distribution jointly with stable device roles."""

import json

import numpy as np
import rtm_repair_memodaydory_hazelgrovesnipe as z
from rtm_repair_memodaydory_hazelgrovesnipe import (
    WEIGHTS,
    b,
    c,
    draw,
    em,
    evidence,
    execute,
    generate,
    history,
    m,
    normalize,
    prior,
    records,
    tree,
    y,
)

SEEDS = range(156401001, 156401005)
LAM = (0.0, 0.5, 0.8, 1.0)
EPS = (0.0, 0.05, 0.1, 0.2, 0.35)


def scenarios(seed, n, k):
    rng = np.random.default_rng(seed)
    roles = rng.choice(4, n, p=WEIGHTS)
    if k <= 4:
        roles.fill(k - 1)
    if k in (5, 6):
        roles.fill(k - 5)
    tags = rng.random((7, 8, n)) < 0.5
    lam = np.full((7, 1, 1), 0.8)
    if k == 8:
        lam[-1] = 0

    def sample():
        d = draw(rng, (7, n))
        special = np.where(
            (rng.random((7, n)) < 0.5)[..., None], [0.05, 0.95], [0.95, 0.05]
        )
        return np.where(rng.random((7, n, 1)) < lam, special, d)

    common = sample()[:, None]
    eps = np.full((7, 1, 1), 0.05)
    if k == 8:
        eps[-1] = 0.2
    swap = tags ^ (rng.random(tags.shape) < eps)
    if k == 9:
        now = rng.choice(4, n, p=WEIGHTS)
    elif k in (5, 6):
        now = 1 - roles
    else:
        now = roles
    parts = np.concatenate((np.broadcast_to(roles, (6, n)), now[None]))
    swap[:, 7] ^= (parts == 1) | ((parts == 2) & (rng.random((7, n)) < 0.5))
    laws = np.where(swap[..., None], common[..., ::-1], common)
    laws[:, 7] = np.where((parts == 3)[..., None], sample(), laws[:, 7])
    return generate(rng, laws, tags), now, laws[-1, 7]


def train(s, n=2048):
    p, coef, plan, R, _ = y.d.train(s, True)
    base = m.Model(p, coef, plan, R, 1.0)
    bank = tree.build(y.Model(base, 0.0, None, None))
    lookup = bank[0].reshape(-1, 3, 2).sum(-1) / b.ALPHA
    (tags, stream), _, _ = scenarios(s + 30000, n, 7)
    _, idx = history(stream, plan, n)
    _, end = c.execute(next(stream), plan._replace(gain=plan.gain[:4]))
    likes = evidence(lookup, idx)
    cur = evidence(lookup, end)
    orbit = np.zeros_like(R)
    orbit[0, 2] = orbit[2, 0] = 0.5
    grid = {}
    score = {}
    for lam in LAM:
        mix = (1 - lam) * R + lam * orbit
        for ep in EPS:
            past, rows, log = records(likes, tags, mix.ravel(), ep)
            last = np.einsum("nki,ni->nk", rows, cur)
            weights, value = em(past.prod(0) * last)
            score[lam, ep] = float(value + log.sum())
            grid[lam, ep] = z.Model(
                base._replace(prior=mix), lookup, ep, weights, weights
            )

    def pick(f):
        return max((pair for pair in score if f(*pair)), key=score.get)

    choices = [
        pick(lambda l, e: True),
        pick(lambda l, e: l == 0),
        pick(lambda l, e: e == 0),
    ]
    return [grid[key] for key in choices], choices, list(score.values())


def predict(models, values, tags, new):
    model, plain, perfect = models
    probs, w, err = z.infer(model, values, tags, new)
    for key, other in (("plain", plain), ("old", perfect)):
        past, states, _ = records(values, tags, other.base.prior.ravel(), other.eps)
        weight = (
            normalize(other.weight * past.prod(0))
            if not new
            else np.broadcast_to(other.weight, w.shape)
        )
        probs[key] = prior(weight, states)
    return probs, w, err


def trial(seed, k, models, n=2048):
    model = models[0]
    (tags, stream), roles, delta = scenarios(seed, n, k)
    buf, idx = history(stream, model.base.plan, n)
    priors, weight, err = predict(models, evidence(model.lookup, idx), tags, k == 9)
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
    models, choices, profile = train(s)
    model = models[0]
    return {
        "eps": model.eps,
        "weights": model.weight.tolist(),
        "choices": choices,
        "profile": profile,
        "params": model.base.params,
        "prior": model.base.prior.tolist(),
        "rows": [trial(s + i * 100, k, models) for i, k in enumerate(m.CASES)],
    }


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
