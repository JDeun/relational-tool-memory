"""GARDENIA. Draw a pilot on shuffled device and source conditions."""

import json
from itertools import product
from random import Random

SEED = 1792101
PAIRS = tuple(product((-1, 1), repeat=2))
DEVICES = tuple(product((-3, 3), (-2, 2), (-7, 1, 7)))
SOURCES = ((4, -4), (-4, 4), (2, 2), (0, 0), (3, -1), (-1, -3))
ARMS = ("HH", "HL", "LH", "LL")
PILOT = (0,) * 32 + (3,) * 32
FORMAT = {
    "sign_order": ["--", "-+", "+-", "++"],
    "latent": "R,C",
    "sources": "first source, second source",
    "draws": "Four hex digits per event. From high to low: joint die 6 bits, independent source dice 3 bits each, independent device selectors 2 bits each. H selects device below 3, L below 1.",
}


def design(rng):
    rows = [
        {
            "moments": [x / 16 for x in d],
            "source": [x / 4 for x in s],
            "device": i,
            "repeat": rep,
            "inside": j < 4,
        }
        for i, d in enumerate(DEVICES)
        for j, s in enumerate(SOURCES)
        for rep in range(3)
    ]
    rng.shuffle(rows)
    return rows


def weights(moments):
    """Integer numerators on a 64-point die, ordered as PAIRS."""
    a, b, c = moments
    values = [16 * (1 + a * r + b * z + c * r * z) for r, z in PAIRS]
    if any(v < 0 or v != int(v) for v in values) or sum(values) != 64:
        raise ValueError("expected a valid joint law in sixty-fourths")
    return tuple(map(int, values))


def event(law, source, draw):
    """Unpack a uniform 16-bit draw. Device and sources do not depend on arm."""
    die = draw >> 10
    for k, w in enumerate(law):
        if die < w:
            break
        die -= w
    else:
        raise ValueError("joint die out of range")
    r, c = PAIRS[k]
    lam, mu = source
    s = 1 if ((draw >> 7) & 7) < 4 + 4 * lam * c else -1
    t = 1 if ((draw >> 4) & 7) < 4 + 4 * mu * r else -1
    return k, PAIRS.index((s, t)), (draw >> 2) & 3, draw & 3


def observe(entry, arm):
    k, l, i, j = entry
    a, b = ARMS[arm]
    r, c = PAIRS[k]
    s, t = PAIRS[l]
    x = r if i < (3 if a == "H" else 1) else s
    y = c if j < (3 if b == "H" else 1) else t
    return str(PAIRS.index((x, y)))


def sample(row, n, rng):
    law = weights(row["moments"])
    draws = [rng.getrandbits(16) for _ in range(n)]
    events = [event(law, row["source"], d) for d in draws]
    audit = {
        "draws": "".join(f"{d:04x}" for d in draws),
        "latent": "".join(str(e[0]) for e in events),
        "sources": "".join(str(e[1]) for e in events),
    }
    return events, audit


def read(events, arms):
    return "".join(observe(e, a) for e, a in zip(events, arms, strict=True))


def generate():
    rng = Random(SEED)
    truth = design(rng)
    seen = []
    audit = []
    for row in truth:
        events, raw = sample(row, len(PILOT), rng)
        seen.append(read(events, PILOT))
        audit.append(raw)
    return {
        "seed": SEED,
        "truth": truth,
        "observed": seen,
        "audit": audit,
        "format": FORMAT,
        "arm_order": ARMS,
        "pairs_by_arm": [32, 0, 0, 32],
    }


if __name__ == "__main__":
    print(
        json.dumps(generate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
