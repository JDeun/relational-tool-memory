"""Independent integer audit of relay decisions from the eight reports alone."""

from itertools import product
from math import comb

import numpy as np


def _advantage(reset, first, last, successes, p):
    """Unnormalized posterior mass for +1 minus mass for -1 at fixed reliability.

    Multiplying by 4**2 * 16**8 keeps every term integral. Even on reset the
    first report still carries information about the shared probe reliability.
    """
    controls = comb(6, successes) * p**successes * (16 - p) ** (6 - successes)
    difference = 0
    for before, after in product((-1, 1), repeat=2):
        initial = 3 if before == 1 else 1
        transition = (3 if after == 1 else 1) if reset else 4 * (before == after)
        one = p if before == first else 16 - p
        two = p if after == last else 16 - p
        difference += after * initial * transition * one * two
    return controls * difference


def _choices(event):
    high, reset, first, last, successes = map(int, event)

    def choose(boundary, high_weight):
        weak = _advantage(boundary, first, last, successes, 10)
        strong = _advantage(boundary, first, last, successes, 15)
        return 1 if (4 - high_weight) * weak + high_weight * strong >= 0 else -1

    soft = 3 if high else 1
    return (
        1,
        choose(0, soft),
        choose(reset, 4 * high),
        choose(reset, 2),
        choose(reset, soft),
    )


def verify(arrays):
    """Check all five policies, correction, and withdrawal without outcome weights."""
    bits = (0, 1)
    signs = (-1, 1)
    events = list(product(bits, bits, signs, signs, range(7)))
    fields = ("events", "decision", "repaired", "rollback")
    for name in fields:
        shape = (len(events), 5) if name == "events" else (5, len(events))
        if name not in arrays:
            raise ValueError(f"Missing relay policy field {name}")
        x = arrays[name]
        if not isinstance(x, np.ndarray) or x.shape != shape or x.dtype != np.int64:
            raise ValueError(f"Invalid relay policy layout for {name}")
    if not np.array_equal(arrays["events"], events):
        raise ValueError("Unexpected relay policy events or event order")
    choices = {event: _choices(event) for event in events}
    original = np.array(list(choices.values()), dtype=np.int64).T
    toggled = np.array(
        [choices[h, 1 - reset, x, y, k] for h, reset, x, y, k in events],
        dtype=np.int64,
    ).T
    for name, expected in (
        ("decision", original),
        ("repaired", original),
        ("rollback", toggled),
    ):
        if not np.array_equal(arrays[name], expected):
            raise ValueError(f"Relay {name} disagrees with exact posterior decisions")
    return {"reproduced": True, "events": len(events), "policies": 5, "restored": True}
