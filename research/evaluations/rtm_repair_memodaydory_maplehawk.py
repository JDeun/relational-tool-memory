"""Anonymous site evidence and exact transfer at the level of mixtures, not wire IDs."""

import json

import numpy as np
import rtm_repair_memodaydory_fernfalcon as h

SEEDS = range(55801001, 55801017)
RATE = np.array([0.04, 0.12, 0.20])
ALPHA = np.linspace(0, 1, 5)
MAT = np.column_stack((1 - ALPHA, ALPHA))


def soft(x):
    a = np.exp(x - x.max())
    return a / a.sum()


def oldlaw(env, change):
    n, p, e = env
    return (n, 1 - p, 0.25 - e) if change else env


def support(rng, env, count=12):
    n, p, e = env
    scores = []
    for _ in range(count):
        scan = rng.choice(1 << n, 2 * n - 1, replace=False)
        table = h.library(n)[int(rng.random() < p)]
        y = table[rng.integers(len(table)), scan] ^ (rng.random(len(scan)) < e)
        mass = []
        for rules in h.library(n):
            diff = np.count_nonzero(rules[:, scan] != y, axis=1)
            a = RATE[:, None]
            mass.append((a**diff * (1 - a) ** (len(scan) - diff)).mean(1))
        scores.append(np.log(MAT @ np.stack(mass)))
    return np.array(scores)


def prior(scores):
    z = scores.sum(0)
    return {
        "site": soft(z),
        "weak": soft(0.25 * z),
        "reset": 0.5 * soft(z) + 0.5 / z.size,
    }


def estimate(basis, weights):
    return h.mix(basis, MAT.T @ weights)


def inputs(data, scores):
    n, targets, _, choices, _ = data
    a = h.basis(data, [*RATE, 0.125])
    j = a[:, :3]
    blank = h.basis((n, targets, np.array([], int), choices, np.array([], int)), RATE)
    arms = {
        "plain": h.mix(a[:, 3:], np.array([[1], [0]])),
        "extra": h.mix(a[:, 3:], np.array([[0], [1]])),
        "half": h.mix(a[:, 3:], np.ones((2, 1))),
        "mix": h.mix(j, np.ones((2, 3))),
        "erase": h.mix(blank, np.ones((2, 3))),
    }
    arms.update({k: estimate(j, w) for k, w in prior(scores).items()})
    return j, arms


def trial(rng, env, change, count=12):
    past = support(rng, oldlaw(env, change))
    rows = []
    for _ in range(count):
        data, key = h.scene(rng, env)
        _, arms = inputs(data, past)
        rows.append(h.assess(arms, key))
    return h.average(rows)


def study(seeds=SEEDS):
    def group(seed):
        rng = np.random.default_rng(seed)
        return [[trial(rng, e, k) for e in h.TEST] for k in (0, 1)]

    return [group(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
