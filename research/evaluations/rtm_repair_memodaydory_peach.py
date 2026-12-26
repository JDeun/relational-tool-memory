"""PEACH. Estimate group retention from paired signs without device labels."""

import json
from fractions import Fraction
from random import Random

import rtm_repair_memodaydory_almond as a

CONTROL = (1, -1, 1, 1)
MEAN = Fraction(1, 16)
INITIAL_SCALE = (121 + Fraction(1, 4)) / 256
REGISTERED_SCALE = Fraction(122, 256)


def assignments():
    rates = [Fraction(i, 4) for i in range(5)]
    Random(1778100).shuffle(rates)
    return rates


def pair(rng, retention):
    old = rng.choice(a.HYPS)
    current = old if rng.randrange(4) < 4 * retention else rng.choice(a.HYPS)
    # Fresh noise for both signs, even when the same device is drawn twice.
    return tuple(
        1 if rng.randrange(32) < a.response(device, CONTROL) else -1
        for device in (old, current)
    )


def estimate(pairs):
    centered = sum((past - MEAN) * (present - MEAN) for past, present in pairs)
    raw = centered / len(pairs) / REGISTERED_SCALE
    return raw, min(Fraction(1), max(Fraction(0), raw))


def summarize(index, pairs):
    raw, estimates = {}, {}
    for n in (32, 512):
        value, clipped = estimate(pairs[:n])
        raw[str(n)] = str(value)
        estimates[str(n)] = str(clipped)
    initial = {
        k: str(Fraction(v) * REGISTERED_SCALE / INITIAL_SCALE) for k, v in raw.items()
    }
    return {
        "id": index,
        "pairs": pairs,
        "raw": raw,
        "estimates": estimates,
        "initial_raw": initial,
    }


def generate():
    records = []
    for index, retention in enumerate(assignments()):
        rng = Random(1778101 + index)
        records.append(summarize(index, [pair(rng, retention) for _ in range(512)]))
    return records


if __name__ == "__main__":
    print(json.dumps(generate(), sort_keys=True))
