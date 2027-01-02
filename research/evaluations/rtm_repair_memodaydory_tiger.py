"""TIGER. Collect confirmed addresses using four new noisy reports."""

import json
import random
from itertools import product

from rtm_repair_memodaydory_kodkod import aggregate

SEED = 1805101
PER_ADDRESS = 80


def observe(rng, a, b):
    s = rng.choice((-1, 1))
    means = (6 * a - s, 5 * b + 2 * s, 5 * a * b - 2 * s, 7 * s)
    return tuple(1 if rng.randrange(16) < 8 + k else -1 for k in means)


def collect(rng, count=PER_ADDRESS):
    records = []
    for address, (a, b) in enumerate(product((-1, 1), repeat=2)):
        for _ in range(count):
            reports = observe(rng, a, b)
            records.append({"id": len(records), "reports": reports, "address": address})
    # Save raw counts. The downstream reader adds the pseudocount once.
    return {"records": records, "counts": aggregate(records)}


if __name__ == "__main__":
    print(
        json.dumps(collect(random.Random(SEED)), sort_keys=True, separators=(",", ":"))
    )
