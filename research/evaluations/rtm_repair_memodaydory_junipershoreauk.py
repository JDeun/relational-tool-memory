"""Cross the assumed next action with the evidence threshold on matched services."""

import json

import numpy as np
from rtm_repair_memodaydory_hazelmeadowpipit import a, b, c, d, e, p, u, w

SEEDS = range(264101001, 264101005)
PLANS = {
    "fixed5": (False, 0.005),
    "fixed0": (False, 0.0),
    "free5": (True, 0.005),
    "free0": (True, 0.0),
}


def next_scores(state, signs, cfg, tabs, bits, explicit, free):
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
    cells = e.immediate(np.stack(future), cfg[0])
    returns = (cells.max(1) if free else cells[:, slot]).mean(1)
    return (probs * returns.reshape(2, 2)).sum(1)


def gate(x, y, bound):
    i, j = d.f.rank(x), d.f.rank(y)
    return (i, j, float(x[i] - x[j])) if i != j and x[i] - x[j] >= bound else None


def intervention(method, free, bound):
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
                    next_scores(s, signs, cfg, tabs, bits, explicit, free)
                    for s in (st, cut)
                ]
                test = gate(x, y, bound)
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


def prepare(seed, k, counts, tables, widths, policy, collect=b.collect):
    logs = [
        collect(seed, 4, k, counts, tables, policy(t))
        for t in ("memory", "analytic", "full")
    ]
    x, y, z = e.h.sessions(logs, widths, ("separate",))
    p.h.annotate(x, logs[0][0], widths)
    for (row, ids, _), (other, ref, _) in zip(x, z, strict=True):
        assert row[2] == other[2] and np.array_equal(row[7], other[7])
        assert ids["memory"] == ref["separate"]
    for items, _ in logs[:2]:
        clean, _ = u.restore(items)
        ext = u.expanded()
        signs = []
        for n, (row, (_, state)) in enumerate(zip(items, clean, strict=True)):
            assert np.max(abs(state - u.compress(ext, n))) < 1e-12
            signs.append(row[6])
            ext = u.external(ext, row[3].sum(1), signs)
    return [x, y, z]


def differing(x, y):
    for (one, _, s), (two, _, t) in zip(x[0], y[0], strict=True):
        assert one[0] == two[0]
        if s["pulse"] != t["pulse"] or one[2] != two[2]:
            return 1
        assert np.array_equal(one[7], two[7])
    return 0


def trial(seed, k, params, collect=b.collect, policy=intervention, grade=p.score):
    logs = {
        tag: prepare(seed, k, *params, lambda t, ab=ab: policy(t, *ab), collect)
        for tag, ab in PLANS.items()
    }
    diffs = {
        a + b: differing(logs[a], logs[b])
        for a, b in (
            ("fixed0", "fixed5"),
            ("free0", "free5"),
            ("fixed0", "free0"),
            ("fixed5", "free5"),
        )
    }
    assert not any(
        row[1].done for group in logs.values() for log in group for row, _, _ in log
    )
    scores = {
        name: grade(items, c.ARMS, "analytic", seed, k) for name, items in logs.items()
    }
    main = scores.pop("fixed5")
    main.update(variants=scores, diverged=diffs)
    return main


def batch(seed):
    params = b.fit(seed)
    return [trial(seed, k, params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
