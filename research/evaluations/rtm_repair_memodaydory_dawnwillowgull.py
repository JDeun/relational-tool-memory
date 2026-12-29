"""Use one complementary experiment to estimate all single-bit effects."""

import json

import numpy as np
import rtm_repair_memodaydory_willowdawntern as w
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(198701001, 198701005)


def sample(seed, R, port, target=True, arm=2, n=192, chunk=48):
    # Complementary settings share a row. Neither outcome is re-used across pairs.
    source = w.stream(seed, 16 + arm)
    ask = port(target, arm)
    take = w.rows(R)
    assert n % chunk == 0
    for _ in range(n // chunk):
        bits = source.choice([False, True], size=(chunk, 6))
        ids = source.choice(take, chunk)
        diff = (ask(bits, ids) - ask(~bits, ids)) * 0.5
        yield ((1.0 - 2.0 * bits) * diff[:, None]).sum(0)


def select(sums, n, looks=1):
    mean = sums / n
    valid = np.flatnonzero(np.abs(mean) > np.sqrt(2.0 * np.log(12 * looks / 0.05) / n))
    return None if len(valid) != 1 else (int(valid[0]), bool(mean[valid[0]] < 0))


def monitor(seed, R, port, stop=False):
    total = np.zeros(6)
    first = None
    for i, q in enumerate(sample(seed, R, port), 1):
        total += q
        n = 48 * i
        candidate = select(total, n, 4)
        if first is None and candidate is not None:
            first = (candidate, n)
            if stop:
                return first
    if stop:
        return None, n
    return select(total, n), first or (None, n), select(total, n, 4)


def compare(seed, k, early=False, mode=None):
    history = w.experience(seed, k)
    R, F, law, port = w.world(seed, k, mode)
    single = w.largest(w.fixed(seed, R, port, True, 1))
    ref = w.largest(w.fixed(seed, R, port))
    full, (short, used), strict = monitor(seed, R, port)
    pick = short if early else full
    S, other = w.tables(R, F, history, pick)
    for name, key in {
        "reference": ref,
        "isolated": single,
        "complete": full,
        "sequential": short,
        "strict": strict,
    }.items():
        other[name] = w.tables(R, F, history, key)[0]
    return (S, law, other), {
        "probe": [
            0,
            2 * used if early else 384,
            int(pick is None),
            int(pick is not None and pick[1]),
        ],
        "decisions": [
            2 * used,
            int(short != full),
            int(full != ref),
            int(full != single),
            int(strict != short),
        ],
    }


def trial(seed, k, trained, n=256):
    return w.run(seed, k, trained, n, compare)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
