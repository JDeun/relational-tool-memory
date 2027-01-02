"""Matched streams of calibration reports, three orders and four stop rules."""

import json

import numpy as np
import rtm_repair_memodaydory_saltprion as f

p, d, c = f.p, f.d, f.c
SEEDS = range(85701001, 85701025)
PRIMARY = "decision_bound"


def reference(rng, mode):
    return rng.random((48, 12)) < p.schedule(mode).reshape(1, 12)


def path(table, rates, bank, order):
    counts = np.zeros(12, int)
    states = []
    w = f.PRIOR.copy()
    upper = abs(table).sum(1)
    for step in range(48):
        if order == "decision":
            idx = f.best(table, w, rates)
        elif order == "cycle":
            idx = step % 12
        else:
            assert order == "info"
            idx = int(f.info(rates, w).round(13).argmax())
        seen = bank[counts[idx], idx]
        counts[idx] += 1
        prob = rates[:, idx]
        w = w * (prob if seen else 1 - prob)
        w /= w.sum()
        gap = float(w @ upper - f.value(table, w))
        states.append((step + 1, w.copy(), gap))
    return states


def choose(states):
    return {
        "full": states[-1],
        "short": states[11],
        "confidence": next((v for v in states if max(v[1]) >= 0.97), states[-1]),
        "bound": next((v for v in states if v[0] >= 6 and v[2] <= 0.00025), states[-1]),
    }


def evaluate(models, s, record):
    raw = np.stack([p.h.raw(net, s, record[1:]) for net in models])
    v = raw @ models[0].target
    return v, raw.sum(2)


def average(w, v, prob):
    return (w[:, None, None] * v).sum(0) / (w @ prob)[:, None]


def assess(rng, net, models, table, mode):
    rates = p.h.maps(net).reshape(3, 12)
    bank = reference(rng, mode)
    options = {}
    for method in ("cycle", "info", "decision"):
        states = path(table, rates, bank, method)
        options.update({method + "_" + k: v for k, v in choose(states).items()})
    ep = p.draw(rng, 256, mode)
    q = ep.dev.task
    record = p.log(ep)
    s = d.posterior(net, record.hist)
    v, prob = evaluate(models, s, record)
    signs = np.stack([c.take(t, q) >= 0 for t in v])
    conflict = (signs != signs[:1]).any((0, 2))
    forecasts = {}
    meta = {}
    for k, (n, w, gap) in options.items():
        forecasts[k] = average(w, v, prob)
        truth = p.TRUTH[mode]
        wrong = int(n < 48 and truth >= 0 and w.argmax() != truth)
        meta[k] = [n, wrong, int(n < 48), round(gap, 9)]
    return {
        "scores": c.grade(ep.dev, q, forecasts, "cycle_full"),
        "stats": meta,
        "conflict": int(conflict.sum()),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    net = p.train(rng)
    models = p.hypotheses(net)
    panel = f.make(models, f.design(rng, net))[0]
    return [assess(rng, net, models, panel, m) for m in range(8)]


def compare(rows, ix, key, ref):
    def stats(k):
        wins = np.array([[t["scores"][k][2] for t in s] for s in rows])
        n = np.array([sum(t["stats"][k][0] for t in s) for s in rows])
        return wins, n

    a, cost = stats(key)
    b, base = stats(ref)
    delta = (a - b).sum(1)
    per = (a - b).sum(0)
    diff = delta[ix].mean(1) * (100 / 8192)
    ratio = cost[ix].sum(1) / base[ix].sum(1)
    return {
        "env": per.tolist(),
        "hits": int(delta.sum()),
        "cost": [int(cost.sum()), int(base.sum())],
        "mean": float(delta.mean() * 100 / 8192),
        "low": float(np.quantile(diff, 0.05)),
        "high": float(np.quantile(ratio, 0.95)),
    }


def summary(rows, key):
    stats = np.array([t["stats"][key][:3] for s in rows for t in s])
    scores = np.array([t["scores"][key] for s in rows for t in s])
    return {
        "scores": scores.sum(0).tolist(),
        "counts": stats.sum(0).tolist(),
        "median": float(np.median(stats[:, 0])),
        "p95": int(np.quantile(stats[:, 0], 0.95, method="inverted_cdf")),
    }


def report(rows, seeds, key):
    ix = np.random.default_rng(seeds[0] + 40000).integers(
        len(rows), size=(20000, len(rows))
    )
    keys = rows[0][0]["scores"]
    return {
        "rows": rows,
        "summary": {k: summary(rows, k) for k in keys},
        "tests": {k: compare(rows, ix, key, k) for k in keys if k != key},
    }


def study(seeds=SEEDS):
    return report([trial(seed) for seed in seeds], seeds, PRIMARY)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
