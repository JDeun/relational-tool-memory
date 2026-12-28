"""Audit a bounded exception rule both inside and outside its stated domain."""

import json

import numpy as np
import rtm_repair_memodaydory_ashyowl as a
import rtm_repair_memodaydory_rainspurfowl as r

KINDS = ("plain", "local", "outside", "double")


def scene(rng, k):
    w = tuple(map(int, rng.integers(5, size=3)))
    area = r.nearby(w)
    choices = sorted(set(r.U) - set(area)) if k == "outside" else area
    e = {
        int(i): r.base(w, int(i)) ^ int(rng.integers(1, 8))
        for i in rng.choice(
            choices, size={"plain": 0, "double": 2}.get(k, 1), replace=False
        )
    }
    return np.asarray(r.table((w, e)))


def trial(rng, k):
    y = scene(rng, k)
    val, cost = a.readings(rng, y)
    log = set()

    def read(i):
        log.add(i)
        if val[i] < 0:
            raise a.Undecided
        return val[i]

    try:
        state = r.learn(read)
    except a.Undecided:
        state = None
    bounded = None if state is None else r.table(state)

    def orig(mode):
        return a.query(lambda i: (val[i], cost[i]), mode)

    def stats(pred, count, spent):
        ok = pred is not None and np.array_equal(pred, y)
        return [
            int(ok),
            int(not ok and pred is not None),
            int(pred is None),
            int(count),
            int(spent),
        ]

    return [
        stats(*orig("adaptive")),
        stats(bounded, len(log), sum(cost[i] for i in log)),
        stats(*orig("all")),
    ]


def study(start, n=16, m=32):
    def group(seed):
        rng = np.random.default_rng(seed)
        return {
            k: np.sum([trial(rng, k) for _ in range(m)], axis=0).tolist() for k in KINDS
        }

    return [group(seed) for seed in range(start, start + n)]


if __name__ == "__main__":
    print(json.dumps([study(s) for s in (52601001, 52701001)], sort_keys=True))
