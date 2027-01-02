"""LOON. Seal independent episodes before exposing only requested port values."""

import json
from fractions import Fraction as F
from random import Random

import rtm_repair_memodaydory_ibis as i

SEEDS = (1754301, 1754302, 1754303)
TEST = (F(1, 4), F(3, 8), F(5, 8), F(3, 4))


def sample(rng, hw, q, n):
    if not 0 < q < 1 or n < 1:
        raise ValueError("invalid design")
    truth = []
    events = []
    for _ in range(n):
        t = -1 if rng.randrange(q.denominator) < q.numerator else 1
        control = [rng.choice(i.S), rng.choice(i.S), rng.choice(i.S), t]
        linked = rng.randrange(2)
        ports = i.trial(rng, hw, control, linked)
        events.append([*ports[:5], linked, *ports[5:]])
        truth.append(control)
    return {"events": events, "truth": truth}


def device(seed, installation, n=1024):
    rng = Random(seed)
    hw = i.wiring(installation)
    return {
        "device": installation,
        "seed": seed,
        "conditions": {str(q): sample(rng, hw, q, n) for q in TEST},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [device(s, d) for s, d in zip(SEEDS, i.SEEDS, strict=True)], sort_keys=True
        )
    )
