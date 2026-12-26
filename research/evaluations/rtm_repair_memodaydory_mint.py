"""MINT. Generate controlled training observations for anonymous devices."""

import json
from itertools import product
from random import Random
from typing import NamedTuple

SEEDS = (1762101, 1762102, 1762103, 1762104)
SIGNS = (-1, 1)


class Wiring(NamedTuple):
    forward: bool
    target: int
    a_order: tuple[int, ...]
    z_order: tuple[int, ...]
    polarity: tuple[int, ...]
    marker: int
    share: int


def wiring(seed: int) -> Wiring:
    """Orders map displayed positions to physical channels. M has no polarity."""
    index = (seed - 1) % 4
    rng = Random(seed)
    a_order = [0, 1, 2]
    z_order = [0, 1, 2]
    rng.shuffle(a_order)
    rng.shuffle(z_order)
    return Wiring(
        forward=(True, False, True, False)[index],
        target=(0, 1, 2, 0)[index],
        a_order=tuple(a_order),
        z_order=tuple(z_order),
        polarity=tuple(rng.choice(SIGNS) for _ in range(7)),
        marker=(27, 21, 24, 29)[index],
        share=(13, 11, 12, 14)[index],
    )


def trial(rng: Random, hw: Wiring, x: int, y: int, link: int) -> list[int]:
    """Return A,B,C,U,M then the (+,−) potential replies of each displayed port."""

    def noise(numerator: int) -> int:
        return 1 if rng.randrange(32) < numerator else -1

    truth = (x, y, x * y)
    front = (x * noise(22), y * noise(25), x * y * noise(23))
    target = truth[hw.target]
    u = target * noise(23)
    marker = link * noise(hw.marker)
    gate = rng.randrange(16) < hw.share
    fresh = target * noise(30)
    shared = link == 1 and gate
    d = (u if shared else fresh) * noise(29)
    v, k = (value for i, value in enumerate(truth) if i != hw.target)
    v *= noise(25)
    k *= noise(24)

    # The command acts before the display polarities. Both commands reuse all draws.
    ports = ((d, -d if shared and hw.forward else d), (v, v), (k, k))
    observed = [front[i] * hw.polarity[j] for j, i in enumerate(hw.a_order)]
    observed.extend((u * hw.polarity[3], marker))
    for j, i in enumerate(hw.z_order, start=4):
        observed.extend(sign * hw.polarity[j] for sign in ports[i])
    return observed


def device(seed: int, repeats: int = 256) -> dict[str, int | list[list[int]]]:
    """Draw a fresh event per forced condition and publish only its assigned replies."""
    hw = wiring(seed)
    rng = Random(f"mint/training/{seed}")
    rows = []
    for x, y, link, command in product(SIGNS, repeat=4):
        start = 5 if command == 1 else 6
        for _ in range(repeats):
            obs = trial(rng, hw, x, y, link)
            rows.append([x, y, link, command, *obs[:5], *obs[start::2]])
    return {"seed": seed, "rows": rows}


if __name__ == "__main__":
    print(json.dumps([device(seed) for seed in SEEDS], sort_keys=True))
