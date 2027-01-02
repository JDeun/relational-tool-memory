"""PANTHER. Independently confirm the location for a new four-sensor family."""

import json
import random
from itertools import product

from rtm_repair_memodaydory_kodkod import aggregate


def observe(a, b, rng):
    s = rng.choice((-1, 1))
    bias = (5 * a - 2 * s, 6 * b + s, 6 * a * b - s, 4 * s)
    return [1 if rng.randrange(16) < 8 + t else -1 for t in bias]


def collect(rng, n):
    records = []
    for location, (a, b) in enumerate(product((-1, 1), repeat=2)):
        for _ in range(n):
            reports = observe(a, b, rng)
            records.append(
                {"id": len(records), "reports": reports, "address": location}
            )
    return {"records": records, "counts": aggregate(records)}


if __name__ == "__main__":
    print(
        json.dumps(
            collect(random.Random(1806101), 96), sort_keys=True, separators=(",", ":")
        )
    )
