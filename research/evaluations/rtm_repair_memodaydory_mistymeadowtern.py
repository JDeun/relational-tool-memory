"""Choose a reference check for pair accuracy after demand is revealed."""

import json

import numpy as np
import rtm_repair_memodaydory_brightfirwren as shift
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_pineduskfinch import a, d, g, h

SEEDS = range(194301001, 194301005)


def reverse(seed):
    return bool(np.random.default_rng(seed + 2000).integers(2))


def world(seed, k):
    R, flag, law = shift.device(seed, k, False, 0.9 if reverse(seed) else 0.1)
    params = shift.fit(seed, k)
    return shift.predict(R, flag, params), shift.predict(R, ~flag, params), R, law


def build(seed, k):
    P, Q, R, law = world(seed, k)
    return 0.5 * (P + Q), law, {"plain": R, "trust": P, "reverseflag": Q}


def panel(seed):
    # Only a selected port discloses its outcome.
    root = np.random.SeedSequence(seed + 25000)
    setup, train, sim, order = map(np.random.default_rng, root.spawn(4))
    rel = setup.uniform(0.53, 0.91, 16)
    fail = setup.choice([0.04, 0.28], 16)
    fee = setup.choice([0.002, 0.025], 16)
    law = np.zeros((16, 2, 4))
    law[:, :, 2] = fail[:, None] * 0.6
    law[:, :, 3] = fail[:, None] * 0.4
    law[:, 0, 0] = law[:, 1, 1] = rel * (1 - fail)
    law[:, 0, 1] = law[:, 1, 0] = (1 - rel) * (1 - fail)
    counts = np.array([[train.multinomial(512, p) for p in pair] for pair in law])
    lik = (counts + 1) / 516.0
    samples = sim.random(16)

    def receive(j):
        cdf = law[j, int(reverse(seed))].cumsum()
        return min(3, int((cdf < samples[j]).sum()))

    return lik, fee, receive, order.permutation(16)


def utility(P, Q, public, u, cost):
    choices = np.stack([g.vote(p) for p in (P, Q, (P + Q) / 2)] + [public])

    def eval_one(dist):
        hits = dist[np.arange(len(u)), choices]
        loss = (choices != public) * (1.0 - u)
        return hits[:, ::2] * hits[:, 1::2] - cost * (loss[:, ::2] + loss[:, 1::2])

    return choices, np.stack([eval_one(P), eval_one(Q)])


def values(p, L, U):
    q = p * L[:, 0] + (1 - p) * L[:, 1]
    post = p * L[:, 0] / q

    def best(p):
        x = p[..., None, None] if isinstance(p, np.ndarray) else p
        return (x * U[0] + (1 - x) * U[1]).max(-2).sum(-1)

    gains = (q * best(post)).sum(1) - best(p)
    assert gains.min() > -1.0e-9
    return gains, (q * (post - p) ** 2).sum(1), post


def select(panel, U, rule, budget):
    L, fee, get, order = panel
    p = 0.5
    used = []
    for _ in range(budget):
        gain, info, post = values(p, L, U)
        if rule in ("value", "information"):
            score = gain - fee if rule == "value" else info
            score[used] = -np.inf
            j = int(score.argmax())
            if rule == "value" and score[j] <= 1.0e-10:
                break
        else:
            j = int(order[len(used)]) if rule == "random" else len(used)
        p = post[j, get(j)]
        used.append(j)
    return float(p), len(used), int(np.rint(fee[used].sum() * 10000))


def inspect(
    seed, k, trained, w, v, coef, act, y, S, pred, ctx, req, banked, budget, cost
):
    P, Q = banked
    wt = m.weights(w, coef, act, y)

    def probs(R):
        z = a.c.mix(h.project(v, trained[1][2], R), wt)
        return z / z.sum(1, keepdims=True)

    choices, U = utility(probs(P), probs(Q), g.public(v), v.u, cost)
    bank = panel(seed)
    data = []
    for key in ("value", "information", "random", "sequential", "noprobe", "allports"):
        p, n, spent = select(
            bank,
            U[:, :, req[::2]],
            key,
            {"noprobe": 0, "allports": 16}.get(key, budget),
        )
        take = (p * U[0] + (1 - p) * U[1]).argmax(0)
        pred[key] = choices[np.repeat(take, 2), np.arange(len(v.u))]
        data.extend((n, spent))
    return {"attempt": data}


def trial(seed, k, trained, n=256, budget=1, cost=0.0):
    banked = []

    def builder(seed, k):
        S, law, controls = build(seed, k)
        banked.extend((controls["trust"], controls["reverseflag"]))
        return S, law, controls

    def diagnostic(*args):
        return inspect(*args, banked, budget, cost)

    return m.trial(seed, k, trained, n, diagnostic=diagnostic, builder=builder)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
