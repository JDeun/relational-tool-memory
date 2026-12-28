"""Allow both comparison paths the same prior against false directionality."""

import json

import numpy as np
import rtm_repair_memodaydory_tideozel as m

i, l, h, p, f, d, c, e = m.i, m.l, m.h, m.p, m.f, m.d, m.c, m.e
SEEDS = range(87501001, 87501041)
CAUTIOUS = np.array([0.25, 0.25, 0.50])


def path(table, rates, bank, method, prior):
    q = h.pairs(rates)
    count = np.zeros(6, int)
    probe = m.separate(q)
    w = prior.copy()
    upper = abs(table).sum(1)
    states = []
    for idx in range(24 if method == "cycle" else 11):
        if method == "cycle":
            j = idx % 6
        elif method == "mixed":
            j = probe if idx % 2 == 0 else h.choose(table, q, w, "decision")
        else:
            j = h.choose(table, q, w, method)
        n = count[j]
        val = int(bank[n, 2 * j]) * 2 + int(bank[n, 2 * j + 1])
        count[j] += 1
        w = w * q[:, j, val]
        w /= w.sum()
        states.append([2 * (idx + 1), w, float(w @ upper - f.value(table, w))])
    return states


def assess(rng, models, table, mode):
    rates = p.h.maps(models[0]).reshape(3, 12)
    bank = e.reference(rng, mode)
    plans = {}
    for prefix, prior in (("", CAUTIOUS), ("old_", f.PRIOR)):
        for method in ("mixed", "cycle", "decision", "info"):
            seq = path(table, rates, bank, method, prior)
            key = "decision_bound" if method == "mixed" else method
            plans[prefix + key] = l.limit(seq)
            plans[prefix + method + "_fixed"] = seq[10]
            if method == "cycle":
                plans[prefix + "cycle_full"] = seq[-1]
    ep = p.draw(rng, 256, mode)
    rec = p.log(ep)
    s = d.posterior(models[0], rec.hist)
    v, prob = e.evaluate(models, s, rec)
    stats = {}
    forecasts = {}
    for key, (n, w, gap) in plans.items():
        forecasts[key] = e.average(w, v, prob)
        truth = p.TRUTH[mode]
        stats[key] = [
            n,
            int(n < 48 and truth >= 0 and w.argmax() != truth),
            int(n < 48),
            round(gap, 9),
        ]
    return {
        "scores": c.grade(ep.dev, ep.dev.task, forecasts, "cycle_full"),
        "stats": stats,
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    net = p.train(rng)
    models = p.hypotheses(net)
    table = f.make(models, f.design(rng, net))[0]
    return [assess(rng, models, table, m) for m in range(8)]


def study(seeds=SEEDS):
    rows = [trial(s) for s in seeds]
    ix = np.random.default_rng(seeds[0] + 40000).integers(
        len(seeds), size=(20000, len(seeds))
    )

    tests = {}
    for ref in ("cycle_full", "old_cycle_full"):
        groups = {str(j): [k for k in range(8) if k != j] for j in range(8)}
        groups.update(all=range(8), known=range(6), flat=(2, 5))
        tests[ref] = {k: i.test(rows, ix, g, ref) for k, g in groups.items()}
    return {
        "rows": rows,
        "tests": tests,
        "summary": {k: e.summary(rows, k) for k in rows[0][0]["scores"]},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
