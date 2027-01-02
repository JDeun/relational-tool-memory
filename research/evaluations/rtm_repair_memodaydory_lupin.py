"""LUPIN. Generate auditable pairs for the two independently masked channels.

Each device sign is either retained or redrawn. A sensor chooses the device
or the masked source with equal probability, giving mean (T+mS)/2. Only
the two observed strings 'role' and 'wire' are inputs to estimation.
"""

import json
from itertools import product
from random import Random

FIRST = 1785101
GROUPS = tuple(product((3, 15, 29), repeat=3))
N = 128
SIGNS = (-1, 1)


def encode(a, b):
    """Pair codes in the order --, -+, +-, ++."""
    return str(2 * int(a > 0) + int(b > 0))


def event(t, fresh, retain, orientation, masks, selectors):
    """A positive selector takes the masked source, a negative one the device."""
    u = t if retain else fresh
    s, v = t, orientation * u
    x = masks[0] * s if selectors[0] == 1 else t
    y = masks[1] * v if selectors[1] == 1 else u
    return {
        "observed": encode(x, y),
        "device": encode(t, u),
        "source": encode(s, v),
        "mask": encode(*masks),
        "selector": encode(*selectors),
        "retain_fresh": encode(1 if retain else -1, fresh),
    }


def channel(rng, numerator, orientation):
    fields = {}
    for _ in range(N):
        t, fresh = rng.choice(SIGNS), rng.choice(SIGNS)
        retain = rng.randrange(32) < numerator
        masks = (rng.choice(SIGNS), rng.choice(SIGNS))
        selectors = (rng.choice(SIGNS), rng.choice(SIGNS))
        sample = event(t, fresh, retain, orientation, masks, selectors)
        for key, value in sample.items():
            fields.setdefault(key, []).append(value)
    columns = {name: "".join(values) for name, values in fields.items()}
    return columns.pop("observed"), columns


def record(group, repeat):
    seed = FIRST + 4 * group + repeat
    rng = Random(seed)
    orientation = -1 if repeat % 2 else 1
    rho = GROUPS[group]
    role, role_details = channel(rng, rho[0], orientation)
    wire, wire_details = channel(rng, rho[2], orientation)
    return {
        "seed": seed,
        "group": group,
        "repeat": repeat,
        "rho_numerators": rho,
        "orientation": orientation,
        "role": role,
        "wire": wire,
        "audit": {"role": role_details, "wire": wire_details},
    }


if __name__ == "__main__":
    result = {
        "experiment": "LUPIN",
        "pair_codes": ["--", "-+", "+-", "++"],
        "rho_order": ["role", "bias", "wire"],
        "rho_denominator": 32,
        "indices": "group and repeat start at zero",
        "selector": "+ selects the masked source, - the device",
        "retain_fresh": "first + retains the old sign, second is the redraw even if unused",
        "records": [record(g, r) for g in range(len(GROUPS)) for r in range(4)],
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))
