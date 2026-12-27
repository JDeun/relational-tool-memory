"""Query-aware interventions under uncertain tool and comparison addresses."""

import json
from functools import cache
from itertools import accumulate
from random import Random

import numpy as np
import rtm_repair_memodaydory_moorhawk as m
from rtm_repair_memodaydory_marshwarbler import adapt, p, w

SEEDS = range(46701001, 46701004)


def calibrate(rng, em, mode, count=16):
    x, y = w.paired(rng, count, mode=mode)
    return adapt(em, w.features(w.evidence(x), w.evidence(y)))[0]["pool"]


def data(rng, n, law, mode, mis=1):
    before = np.array([rng.randrange(4) for _ in range(2 * n)])
    if mode == "independent":
        after = np.array([rng.randrange(4) for _ in before])
    else:
        after = {"same": before, "reverse": 3 - before, "cycle": (before + 1) % 4}[mode]
    old = w.evidence(w.logs(rng, before, 64))
    obs = w.logs(rng, after, 1)[:, 0]
    rows = w.r.table()[0]
    y = np.array(
        [
            p.PAIR[w.r.sample(rng, list(accumulate(rows[o][i])))]
            for o, i in zip(obs, after, strict=True)
        ]
    ).reshape(n, 2, 2)

    def prob(l):
        prior = p.transfer(old, l)
        return w.unit(np.einsum("ik,ikp->ip", prior, w.channel()[1][obs])).reshape(
            n, 2, 4
        )

    numeric = np.array([[rng.uniform(-1, 1) for _ in range(3)] for _ in range(n)])
    ans = np.where(numeric[:, :2] > numeric[:, 2:], 1, -1)
    source = np.array([rng.randrange(2) for _ in range(n)])
    second = source ^ np.array([int(rng.randrange(8) < mis) for _ in range(n)])
    truth = np.stack([source, second], 1)
    noisy = np.array(
        [
            [[rng.randrange(4) == 0 for _ in range(2)] for _ in range(6)]
            for _ in range(n)
        ]
    )
    return {
        "numeric": numeric,
        "ans": ans,
        "prob": prob(law),
        "ignore": prob(w.UNIFORM),
        "target": y[np.arange(n), second],
        "general": ans[np.arange(n), source],
        "evidence": truth[:, None, :] ^ noisy,
    }


def belief(u, v, mis):
    weights = np.array(m.prior(mis), dtype=float) * np.array(
        [3.0 ** (i * u + j * v) for i, j in m.H]
    )
    a = weights.reshape(2, 2) / weights.sum()
    return np.stack([a.sum(1), a.sum(0)])


def risks(data, q):
    first = data["ans"] @ q[0]
    later = np.einsum("i,nij->nj", q[1], data["prob"] @ p.PAIR)
    return 0.5 - 0.25 * np.abs(first) - 0.125 * np.abs(later).sum(1)


def routes(data, mode, mis=1, budget=6):
    n = len(data["ans"])

    @cache
    def solve(u, v, k):
        q = belief(u, v, mis)
        stop = risks(data, q)
        if mode == "address":
            stop = np.full(n, q.min(1).mean())
        vals = [stop]
        if k and mode != "none":
            for a in m.B:
                choice = float(m.price(a))
                for b in m.B:
                    step = 2 * b - 1
                    nxt = solve(u + step * (a == 0), v + step * (a == 1), k - 1)[0]
                    choice = choice + (0.25 + 0.5 * q[a, b]) * nxt
                vals.append(choice)
        z = np.stack(vals)
        return z.min(0), (z <= z.min(0) + 1e-13).argmax(0) - 1

    initial = solve(0, 0, budget)[0]

    def follow(i):
        u = v = 0
        calls = [0, 0]
        for t, row in enumerate(data["evidence"][i][:budget]):
            a = solve(u, v, budget - t)[1][i]
            if a < 0:
                break
            calls[a] += 1
            delta = int(2 * row[a] - 1)
            u += delta * int(a == 0)
            v += delta * int(a == 1)
        return belief(u, v, mis), calls

    q, calls = map(np.asarray, zip(*(follow(i) for i in range(n)), strict=True))
    solve.cache_clear()
    return q, calls, initial


def metrics(d, q, calls):
    a = np.einsum("ni,ni->n", q[:, 0], d["ans"])
    b = np.einsum("ni,nij->nj", q[:, 1], d["prob"] @ p.PAIR)
    basic = np.where(a >= 0, 1, -1) == d["general"]
    ok = np.where(b >= 0, 1, -1) == d["target"]
    cost = calls @ np.array([1 / 64, 2 / 64])
    total = 1 - 0.5 * basic - 0.5 * ok.mean(1) + cost
    estimated = 0.5 - 0.25 * np.abs(a) - 0.125 * np.abs(b).sum(1) + cost
    return {
        "loss": float(total.mean()),
        "estimated": float(estimated.mean()),
        "general": int(basic.sum()),
        "tool": int(ok.sum()),
        "pair": int(ok.all(1).sum()),
        "calls": calls.sum(0).tolist(),
        "skip": int((calls.sum(1) == 0).sum()),
    }


def trial(seed):
    rng = Random(seed)
    em = w.learn(rng)["em"]
    result = {}
    for env in p.LAWS:
        d = data(rng, 256, calibrate(rng, em, env), env)
        result[env] = {}
        for k in ("none", "address", "answer"):
            q, calls, initial = routes(d, k)
            row = metrics(d, q, calls)
            if k != "address":
                row["planned"] = float(initial.mean())
            result[env][k] = row
        assert (
            result[env]["answer"]["planned"] <= result[env]["none"]["planned"] + 1.0e-12
        )
    return {"seed": seed, "env": result}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
