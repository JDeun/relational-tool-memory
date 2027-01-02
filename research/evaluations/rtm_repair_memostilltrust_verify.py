"""R8358. Independently enumerate rules and reconstruct selected write outcomes."""

from math import log

import numpy as np
import rtm_repair_memostilltrust_policy as p
from rtm_repair_memostill_check import trust

io, PINS = p.io, p.PINS
DEST = p.file(8358, "verify")
eq = np.testing.assert_array_equal


def replay(gate, j):
    """Enumerate both replies, breaking equal scores by ascending rule ID."""
    codes = np.array([15, 240, 51, 204, 85, 170, 102, 153], np.uint8)
    rules = np.unpackbits(codes[:, None], axis=1, bitorder="little")
    chosen = np.empty((256, 2, 2, 7), dtype=np.int64)
    actions = np.empty((256, 2, 2, 8, 7), dtype=bool)
    for i in range(256):
        scores = gate["scores"][j, i]
        states = gate["states"][i]
        support = gate["support"][i]
        for bit in (0, 1):
            candidates = np.flatnonzero(rules[:, gate["choice"][i]] == bit)
            free = max(candidates, key=scores[0].__getitem__)
            available = gate["slot"][j, i, bit].tolist()
            for mode in (0, 1):
                valid = support if mode == 0 else ~support
                subset = candidates[valid[candidates]]
                if len(subset) != 2:
                    raise ValueError("Expected two compatible historical rules")
                keep = max(subset, key=scores[0].__getitem__)
                gap = free if scores[0, free] - scores[0, keep] > 0.2 else keep
                finite = [
                    max(
                        candidates,
                        key=lambda k: 8 * row[k] + (log(9) if valid[k] else 0),
                    )
                    for row in scores
                ]
                selected = [finite[0], keep, free, gap, *finite]
                chosen[i, mode, bit] = selected
                for arm, rule in enumerate(selected):
                    if arm < 4:
                        result = gate["writes"][j, i, bit, available.index(rule)]
                    else:
                        result = rules[rule, states]
                    actions[i, mode, bit, :, arm] = result
    return chosen, actions


def verify(gate, a, z, score, j):
    rule, actions = replay(gate, j)
    eq(rule, a["rule"][j])
    eq(actions, a["actions"][j])
    success = np.empty((256, 2, 7), dtype=bool)
    for i, bit in enumerate(z["reply"]):
        keep = gate["states"][i] != gate["choice"][i]
        eq(keep.sum(), 7)
        eq(keep, z["keep"][i])
        eq(z["target"][i, ~keep], bit)
        for mode in (0, 1):
            errors = actions[i, mode, bit, keep] != z["target"][i, keep, None]
            success[i, mode] = ~errors.any(axis=0)
    eq(success, score["success"][j])
    actual = {k: v[j] for k, v in score.items()}
    return {"success": success, **trust(success, z["group"], actual)}


def report():
    gate = io.load(p.h.DEST, PINS[8353])
    z = io.load(p.h.p.file(8354, "score"), PINS[8354])
    a = io.load(p.DEST, PINS[8356])
    score = io.load(p.file(8357, "score"), PINS[8357])
    return {
        "run": 8358,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8353, 8354, 8356, 8357)],
        "layout": "Enumerate compatible rules for both replies and histories. Check recorded writes, direct decisions, seven-state counts and paired contrasts.",
    }, p.stack([verify(gate, a, z, score, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
