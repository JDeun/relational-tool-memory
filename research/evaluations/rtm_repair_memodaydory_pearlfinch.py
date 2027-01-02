"""Transfer uncertainty across stale, aligned and independent tools."""

import json
from collections import Counter
from random import Random

import rtm_repair_memodaydory_rainquail as r

SEEDS = range(45701001, 45701005)


def prior(w):
    total = sum(w)
    assert total > 0
    mix = tuple(4 * (w[i] + w[3 - i]) + total for i in r.K)
    brute = tuple(
        sum(v * (1 + 4 * (i == j) + 4 * (i == 3 - j)) for j, v in enumerate(w))
        for i in r.K
    )
    assert mix == brute
    return {
        "ignore": (1,) * 4,
        "trust": w,
        "either": tuple(w[i] + w[3 - i] for i in r.K),
        "blend": mix,
    }


def combine(old, new):
    return tuple(a * b for a, b in zip(old, new, strict=True))


def run(seed, n=128):
    rng = Random(seed)
    rows, _, cdfs = r.table()
    out = {}
    for k in r.K:

        def story(i):
            return [r.sample(rng, cdfs[i]) for _ in range(64)]

        for _ in range(n):
            log = r.sample(rng, cdfs[k])
            row = rows[log]
            truth = r.f.PAIRS[r.sample(rng, list(r.accumulate(row[k])))]
            current = story(k)
            history = {
                "same": story(k),
                "shift": story(3 - k),
                "unrelated": story(rng.randrange(4)),
            }
            past = {a: prior(r.fit(v)) for a, v in history.items()}
            for budget in (0, 4, 16, 64):
                new = r.fit(current[:budget])
                ref = r.predict(new, row)[0][0]
                for mode, priors in past.items():
                    group = out.setdefault(mode, {}).setdefault(budget, {})
                    for tag, q in priors.items():
                        counts = group.setdefault(tag, Counter())
                        r.grade(counts, truth, k, ref, *r.predict(combine(q, new), row))
    for b in (0, 4, 16, 64):
        assert (
            out["same"][b]["ignore"]
            == out["unrelated"][b]["ignore"]
            == out["shift"][b]["ignore"]
        )
    return {"seed": seed, "rows": out}


def study(seeds=SEEDS):
    return [run(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
