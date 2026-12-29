"""Skip a query only when the neutral model assigns it zero gain."""

import json

import numpy as np
import rtm_repair_memodaydory_meadowcreekwren as a
import rtm_repair_memodaydory_sandbarfinch as m

SEEDS = range(179301001, 179301005)


def gate(tab):
    def choose(w, u, history, model, coef):
        rows = a.h.channel(w, coef, "memory")
        s = m.score(rows, u, tab)
        x = rows[0]
        prior = m.value(0.55 + 0.45 * x, 0.45 * (1 - x), u, tab)
        assert np.min(s - prior) > -1e-12
        return np.where(s.max(0) - prior <= 1e-12, 3, m.b.pick(s))

    return choose


def trial(seed, k, trained, tab, n=2048):
    (v, raw), ctx = a.event(seed, k, n, trained, gate(tab))
    out = a.vote(v, raw, 0)
    pred, err = a.controls(ctx, trained, 0, out)
    info = {"route": a.a.counts(ctx[1])}
    for key, rule in [("always", m.policy(tab)), ("random", "random"), ("off", 3)]:
        other, ref = a.event(seed, k, n, trained, rule)
        pred[key] = a.vote(*other, 0)
        if key == "always":
            mask = ctx[1] != ref[1]
            assert (ctx[1][mask] == 3).all()
            assert (out[~mask] == pred[key][~mask]).all()
            info["skipped"] = [int(mask.sum()), int((pred[key] != out).sum())]
    np.testing.assert_array_equal(pred["none"], pred["off"])
    return a.c.report(ctx[3], pred, err, info)


def batch(seed):
    trained = a.c.fit(seed)
    table = m.compile_table(trained[1][2])
    return [
        table.tolist(),
        [trial(seed + 100 * k, k, trained, table) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
