"""ASTER. Same events and measurement draws, three prespecified allocations."""

import json
from itertools import product
from random import Random

import rtm_repair_memodaydory_gardenia as g

DEVICES = tuple(product((-5, 5), (-7, 7), (-11, -1, 13)))
SOURCE = ((1, -1), (1, 1), (-0.5, 0.5), (0, 0), (0.75, 0.25), (-0.75, -0.25))
SCHEDULES = {
    "weighted": (144, 48, 48, 16),
    "uniform": (64,) * 4,
    "same": (128, 0, 0, 128),
}
SEED = 1793101


def table(law):
    a, b, d = law
    keys = tuple(
        k
        for k, (r, c) in enumerate(g.PAIRS)
        for _ in range(32 + a * r + b * c + d * r * c)
    )
    if len(keys) != 128:
        raise ValueError("not a joint distribution in 128ths")
    return keys


def event(keys, source, draw):
    k = keys[draw >> 10]
    r, c = g.PAIRS[k]
    v, w = source
    s = 1 if ((draw >> 7) & 7) < 4 + 4 * v * c else -1
    t = 1 if ((draw >> 4) & 7) < 4 + 4 * w * r else -1
    return k, g.PAIRS.index((s, t)), (draw >> 2) & 3, draw & 3


def schedule(lengths):
    return tuple(i for i, n in enumerate(lengths) for _ in range(n))


def generate():
    rng = Random(SEED)
    jobs = list(product(range(12), range(6), range(3)))
    rng.shuffle(jobs)
    truth = []
    observed = {name: [] for name in SCHEDULES}
    audit = []
    for i, j, rep in jobs:
        law = DEVICES[i]
        keys = table(law)
        source = SOURCE[j]
        draws = [rng.getrandbits(17) for _ in range(256)]
        latent = [event(keys, source, x) for x in draws]
        truth.append(
            {
                "moments": [x / 32 for x in law],
                "source": source,
                "device": i,
                "inside": j < 4,
                "repeat": rep,
            }
        )
        for name, sizes in SCHEDULES.items():
            observed[name].append(g.read(latent, schedule(sizes)))
        audit.append(
            {
                "draws": "".join(f"{x:05x}" for x in draws),
                "latent_sources": "".join(str(k) + str(l) for k, l, _, _ in latent),
            }
        )
    return {
        "observed": observed,
        "truth": truth,
        "audit": audit,
        "seed": SEED,
        "arms": SCHEDULES,
        "states": g.PAIRS,
    }


if __name__ == "__main__":
    print(
        json.dumps(generate(), allow_nan=False, sort_keys=True, separators=(",", ":"))
    )
