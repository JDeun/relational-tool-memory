"""MARJORAM. Independent small and large training samples on eight MINT devices."""

import json
from itertools import product
from random import Random

from rtm_repair_memodaydory_mint import SIGNS, trial, wiring

SEEDS = tuple(range(1765101, 1765109))
REPEATS = (8, 64)


def device(seed: int, repeats: int) -> dict:
    hw = wiring(seed)
    rng = Random(f"marjoram/training/{seed}/{repeats}")
    rows = []
    for x, y, link, command in product(SIGNS, repeat=4):
        start = 5 if command == 1 else 6
        for _ in range(repeats):
            obs = trial(rng, hw, x, y, link)
            rows.append([x, y, link, command, *obs[:5], *obs[start::2]])
    return {"seed": seed, "repeats": repeats, "rows": rows}


if __name__ == "__main__":
    print(
        json.dumps([device(s, n) for s, n in product(SEEDS, REPEATS)], sort_keys=True)
    )
