"""Alternate uniform-versus-directional discrimination and answer gain."""

import json

import numpy as np
import rtm_repair_memodaydory_cloudgull as i
import rtm_repair_memodaydory_seaglassjay as l

h = i.h
p, f, d, c, e = h.p, h.f, h.d, h.c, h.e
SEEDS = range(87301001, 87301041)


def separate(q):
    overlap = np.sqrt(q[:2] * q[2]).sum(2)
    return int((1 - overlap).min(0).round(13).argmax())


def mixed(table, rates, bank, only=False):
    q = h.pairs(rates)
    probe = separate(q)
    count = np.zeros(6, int)
    w = f.PRIOR.copy()
    upper = abs(table).sum(1)
    states = []
    for idx in range(11):
        j = probe if only or idx % 2 == 0 else h.choose(table, q, w, "decision")
        n = count[j]
        val = int(bank[n, 2 * j]) * 2 + int(bank[n, 2 * j + 1])
        count[j] += 1
        w = w * q[:, j, val]
        w /= w.sum()
        states.append([2 * (idx + 1), w, float(w @ upper - f.value(table, w))])
    return states


limit = l.limit


def assess(rng, models, table, mode):
    rates = p.h.maps(models[0]).reshape(3, 12)
    bank = e.reference(rng, mode)
    plans = {
        "decision_bound": limit(mixed(table, rates, bank)),
        "distance": limit(mixed(table, rates, bank, True)),
    }
    for method in ("cycle", "info", "decision"):
        seq = h.path(table, rates, bank, method)
        plans.update(
            {
                method + "_" + k: v
                for k, v in {
                    "full": seq[-1],
                    "old": h.options(seq)["bound"],
                    "capped": limit(seq),
                    "fixed": seq[10],
                }.items()
            }
        )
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
    tests = {
        str(j): i.test(rows, ix, [k for k in range(8) if k != j]) for j in range(8)
    }
    tests.update(
        all=i.test(rows, ix, range(8)),
        known=i.test(rows, ix, range(6)),
        flat=i.test(rows, ix, (2, 5)),
    )
    return {
        "rows": rows,
        "tests": tests,
        "summary": {k: e.summary(rows, k) for k in rows[0][0]["scores"]},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
