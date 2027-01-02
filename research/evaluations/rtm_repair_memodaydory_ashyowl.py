"""Explore missing response terms by querying a noisy, revisitable fixture."""

import json

import numpy as np
import rtm_repair_memodaydory_greyswallow as g
import rtm_repair_memodaydory_tarntit as t

SEEDS = range(51801001, 51801033)
KINDS = ("single", "masked", "combinations", "exception")
MODES = ("single", "check", "adaptive", "all")


def fixture(rng, kind):
    y = np.zeros(32, dtype=int)
    masks = []
    for j in range(3):
        a, b, c, d, e = map(int, rng.permutation(t.BITS))
        terms = {
            "single": (a,),
            "masked": (a, b | c),
            "combinations": (a | b, c | d | e),
            "exception": (a,),
        }[kind]
        masks.append(terms)
        for i in t.U:
            y[i] |= int(t.answer(terms, i)) << j
    if kind == "exception":
        y[masks[0][0] | masks[1][0] | masks[2][0]] ^= 1
    return y


def readings(rng, y):
    raw = g.measure(rng, y)
    s = np.log(g.VALUES)[raw].cumsum(axis=1)
    ordered = np.sort(s, axis=2)
    sufficient = ordered[:, :, -1] - ordered[:, :, -2] > np.log(22400)
    ok = sufficient.any(1)
    k = np.where(ok, sufficient.argmax(1), 63)
    v = s[np.arange(32), k].argmax(1)
    return np.where(ok, v, -1), k + 1


class Undecided(Exception):
    pass


def query(observed, mode):
    log = {}

    def read(i):
        if i not in log:
            log[i] = observed(i)
        if log[i][0] == -1:
            raise Undecided
        return log[i][0]

    def bit(j):
        def access(i):
            return bool(read(i) & (1 << j))

        if mode == "adaptive":
            return t.learn(access)[0]
        one = t.fixed(access, 1)
        if mode == "check" and access(31) != t.answer(one, 31):
            return t.fixed(access, 2)
        return one

    try:
        if mode == "all":
            pred = np.array([read(i) for i in t.U])
        else:
            terms = [bit(j) for j in range(3)]
            pred = sum(np.array(t.table(v), int) << j for j, v in enumerate(terms))
    except Undecided:
        pred = None
    return pred, len(log), int(sum(v for _, v in log.values()))


def run(rng, kind):
    y = fixture(rng, kind)
    v, cost = readings(rng, y)
    out = []
    for mode in MODES:
        pred, n, k = query(lambda i: (v[i], cost[i]), mode)
        ok = pred is not None
        diff = pred != y if ok else np.ones(32, bool)
        out.append(
            [
                int(not diff.any()),
                int(ok and diff.any()),
                int(not ok),
                n,
                k,
                int(diff.sum()),
                int(diff[list(t.BITS)].sum()),
            ]
        )
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    return {k: np.sum([run(rng, k) for _ in range(24)], 0).tolist() for k in KINDS}


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
