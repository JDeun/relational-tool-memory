"""Detect single effects and pair interactions from randomized physical inputs."""

import json

import numpy as np
import rtm_repair_memodaydory_greyforestchat as e
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(199701001, 199701005)
PAIRS = np.triu_indices(6, 1)


def design(bits):
    x = 1.0 - 2.0 * bits
    return np.column_stack([x, x[:, PAIRS[0]] * x[:, PAIRS[1]]])


def measure(seed, R, port, stop=True):
    rng = e.b.w.stream(seed, 21)
    ask = port(True, 5)
    take = e.b.w.rows(R)
    total = np.zeros(21)
    chosen = None
    for i in range(1, 5):
        bits = rng.choice([False, True], size=(96, 6))
        reply = ask(bits, rng.choice(take, 96))
        total += reply @ design(bits)
        n = i * 96
        valid = np.flatnonzero(
            np.abs(total / n) > np.sqrt(2.0 * np.log(2 * 21 * 4 / 0.05) / n)
        )
        if len(valid) == 1 and chosen is None:
            j = int(valid[0])
            chosen = (j, bool(total[j] < 0)), n
            if stop:
                return chosen
    if stop:
        return None, n
    final = np.flatnonzero(np.abs(total / n) > np.sqrt(2.0 * np.log(42 / 0.05) / n))
    return (chosen or (None, n)), (
        None if len(final) != 1 else (int(final[0]), bool(total[final[0]] < 0))
    )


def apply(R, F, hist, key):
    if key is None:
        return R
    j, rev = key
    flag = (design(F.reshape(-1, 6))[:, j] < 0).reshape(F.shape[:2])
    return e.b.w.c.shift.predict(R, flag ^ rev, hist[1])


def prepare(seed, k, history, mode=4):
    R, F, law, port = e.b.w.world(seed, k, mode)
    (choice, n), full = measure(seed, R, port, False)
    alt, used = e.b.monitor(seed, R, port, True)
    _, other = e.b.w.tables(R, F, history, None)
    other["complete"] = apply(R, F, history, full)
    other["complement"] = apply(R, F, history, alt)
    chosen = apply(R, F, history, choice)
    data = [0, n, int(choice is None), int(choice is not None and choice[1])]
    diag = [
        int(choice is not None and choice[0] >= 6),
        int(choice != full),
        int(alt is None),
        2 * used,
    ]
    return (chosen, law, other), {"probe": data, "decisions": diag}


def trial(seed, k, trained, n=256):
    return e.study_one(seed, k, trained, n, prepare, 1.0)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
