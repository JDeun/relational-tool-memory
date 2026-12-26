"""R8359. Freeze the three score gaps and both potential confirmation paths."""

import numpy as np
import rtm_repair_memostill_policy as h
from rtm_repair_memobindroles_policy import stack
from rtm_repair_memopair_support import table

io, PINS, REG = h.io, h.PINS, h.p.REG


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memostillbudget-{label}.json"


DEST = file(8359, "policy")


def freeze(gate, j):
    """Use each potential first reply in isolation, without any actual reply."""
    eq = np.testing.assert_array_equal
    eligible = gate["one"]
    eq(eligible.sum(axis=-1), 2)
    ranks = np.sort(np.where(eligible[:, :, None], gate["scores"][j, :, None], -np.inf))
    gap = ranks[..., -1] - ranks[..., -2]
    if not np.isfinite(gap).all():
        raise ValueError("Invalid gap between the two surviving rules")

    one = np.take(gate["actions"][j], [0, 6, 7, 8], axis=-1)
    eq(one[..., 0], gate["writes"][j, :, :, 0])
    # Follow-up answers resolve a rule ID. Use the actual write for that
    # rule, preserving the possibility that its output differs from the rule.
    rule = gate["resolved"]
    matches = gate["slot"][j, :, :, :2, None] == rule[:, :, None, :]
    eq(matches.sum(axis=2), 1)
    slot = matches.argmax(axis=2)
    written = gate["writes"][
        j, np.arange(256)[:, None, None], np.arange(2)[None, :, None], slot
    ]
    direct = table()[rule[..., None], gate["states"][:, None, None, :]].astype(bool)
    two = np.stack((written, direct, direct, direct), axis=-1)
    return {"gap": gap, "one": one, "two": two}


def report():
    gate = io.load(h.DEST, PINS[8353])
    return {
        "run": 8359,
        "registration": REG,
        "sources": [PINS[8353]],
        "layout": "Model, request and first reply. Hybrid, hidden and character gaps. One- and two-check actions use the live write and three direct readers.",
    }, stack([freeze(gate, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
