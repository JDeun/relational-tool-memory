"""Trust a directional change only for a predicted gain on the scheduled next probe."""

import json

import numpy as np
import rtm_repair_memodaydory_dustmeregull as p
import rtm_repair_memodaydory_frostoakrobin as d
from rtm_repair_memodaydory_dustmeregull import a, b, c, e, u, w

SEEDS = range(263101001, 263101013)
MIN_GAIN = 0.005


def next_scores(state, signs, cfg, tabs, bits, explicit):
    slot = int((len(signs) + 1) % 3 == 2)
    probs = tabs[:2].sum(-1) @ u.mode(state)
    future = []
    for i in (0, 1):
        path = [*signs, bits[i]]
        for evidence in tabs[i].sum(2):
            if explicit:
                seen = u.mode(u.step(state, evidence, path))
            else:
                seen = d.two(state, evidence, path)[0]
            future.append(seen)
    returns = e.immediate(np.stack(future), cfg[0])[:, slot].mean(1)
    return (probs * returns.reshape(2, 2)).sum(1)


def gate(x, y):
    i, j = d.f.rank(x), d.f.rank(y)
    return (i, j, float(x[i] - x[j])) if i != j and x[i] - x[j] >= MIN_GAIN else None


def intervention(method):
    at = None

    def choose(st, signs, cfg, tabs, bits, pool):
        nonlocal at
        n = len(signs)
        test = None
        gain = 0
        if at is not None:
            i = n % 3
        else:
            explicit = method == "full"
            if n <= 20 and c.overlap(pool):
                cut = c.product(st)
                c.check(st, cut, tabs, pool)
                x, y = [
                    next_scores(s, signs, cfg, tabs, bits, explicit) for s in (st, cut)
                ]
                test = gate(x, y)
            if test is not None:
                left, right, gain = test
                assert bits[left] != bits[right] and np.array_equal(
                    tabs[left], tabs[right]
                )
                i = right if method == "analytic" else left
                at = n
            else:
                i = w.choose(
                    st, signs, cfg, tabs, bits, pool, "full" if explicit else "memory"
                )[0]
        idx = 0 if at is None else min(n - at + 1, 5)
        notes = {key: int(j == idx) for j, key in enumerate(p.WINDOWS)}
        notes["expected"] = round(1e9 * gain)
        return i, notes if method == "memory" else {}

    return choose


def batch(seed):
    params = b.fit(seed)
    return [p.compare(seed, k, *params, policy=intervention) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
