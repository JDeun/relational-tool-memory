"""A preassigned one-measurement validation experiment with a bounded paired contrast."""

import itertools
import json

import numpy as np
import rtm_repair_memodaydory_polarjay as r

w, d = r.w, r.d
SEEDS = range(69101001, 69101013)
LIMITS = (512, 2048)


def contrast(same, new, old_reward, new_reward, known):
    observed = np.where(new, 2 * new_reward - 1, 1 - 2 * old_reward)
    return np.where(same | known, new_reward - old_reward, observed)


def verify():
    n = 0
    for v in itertools.product((0, 1), repeat=6):
        a, b, c, f, i, j = v
        old = (a, b)[i]
        alt = (c, f)[j]
        known = a == b and c == f
        terms = [int(contrast(False, new, old, alt, known)) for new in (False, True)]
        assert sum(terms) == 2 * (alt - old) and max(map(abs, terms)) <= 1
        if i == j:
            assert int(contrast(True, False, old, alt, False)) == alt - old
        n += 1
    return n


def evidence(plans, l, o, z, coin):
    old, new = [plans[k][0] for k in ("old", "new")]
    same = old == new
    # Couple with the uniform control whenever the policies disagree.
    a = np.where(same, old, (coin < 0.5).astype(int))
    y = w.probe(o, z, a)
    key = w.fire(o, z) @ np.array([2, 1])

    def reward(k):
        choice, j = plans[k]
        win = np.stack(
            [
                d.predict(j, l, choice, np.full_like(y, i))[0][:, 2] == key
                for i in (0, 1)
            ],
            1,
        )
        known = win[:, 0] == win[:, 1]
        reward = win[:, 0].astype(int)
        idx = np.flatnonzero(a == choice)
        reward[idx] = win[idx, y[idx]]
        return reward, known

    u, k1 = reward("old")
    v, k2 = reward("new")
    known = k1 & k2
    out = contrast(same, a == new, u, v, known)
    assert np.max(abs(out)) <= 1
    return out, [int(v.sum()) for v in (same, ~same & known)]


def mixture(scores):
    trace = np.cumsum(
        np.log1p(scores[:, None] * np.array([1 / 16, 1 / 8, 1 / 4, 1 / 2])), 0
    )
    idx = np.flatnonzero(np.logaddexp.reduce(trace, axis=1) >= np.log(80.0))
    return int(idx[0] + 1) if len(idx) else 0


def group(rng, m, mode):
    o, z = r.shifted(rng, 256, mode)
    b = r.solve(o, z.change @ np.array([2, 1]))
    v, t = r.shifted(rng, LIMITS[-1], mode)
    plans, l = r.prepare(m, v, b)
    coin = rng.random(len(v.x))
    diff, counts = evidence(plans, l, v, t, coin)
    alt = r.contributions(
        plans, l, w.log(v, t, coin, 0.5), w.fire(v, t) @ np.array([2, 1])
    )
    when = {
        "mix": mixture(diff),
        "single": r.threshold(diff),
        "original": r.threshold(alt),
    }
    hits = r.compare(m, b, *r.shifted(rng, 256, mode))

    def stats(k, limit):
        time = when[k]
        selected = bool(0 < time <= limit)
        score = hits["new" if selected else "old"]
        return [
            int(selected),
            score,
            time if selected else limit,
            int(score > hits["old"]),
            int(score < hits["old"]),
        ]

    return {
        "when": when,
        "hits": hits,
        "counts": counts,
        "stats": {k: [stats(k, n) for n in LIMITS] for k in when},
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    m = d.train(rng)
    return [group(rng, m, i) for i in range(4)]


def study(seeds=SEEDS):
    cases = verify()
    rows = [trial(n) for n in seeds]
    totals = [
        {
            k: np.sum([s[i]["stats"][k] for s in rows], 0).tolist()
            for k in rows[0][0]["stats"]
        }
        for i in range(4)
    ]
    baseline = [sum(s[i]["hits"]["old"] for s in rows) for i in range(4)]
    passed = totals[0]["mix"][1][1] >= baseline[0] and all(
        totals[i]["mix"][1][1] > totals[i]["original"][1][1] for i in (1, 3)
    )
    return {
        "cases": cases,
        "rows": rows,
        "totals": totals,
        "baseline": baseline,
        "passed": passed,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
