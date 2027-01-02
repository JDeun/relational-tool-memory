"""R6136. Conditional input routing with indistinguishable real exceptions."""

from itertools import combinations, product

import numpy as np
import rtm_repair_select_data as data

REG = "c9912033bc1f4891568536e65f83609dd67632fb"
PINS = data.PINS
io = data.io
DEST = data.file(6136, "fork-data")
SETTINGS = np.array(list(product(range(2), repeat=4)), np.int8)
OBSERVED = SETTINGS[SETTINGS.sum(1) % 2 == 0]
QUERIES = SETTINGS[SETTINGS.sum(1) % 2 == 1]
RULES = [(a, b, reverse) for a, b in combinations(range(4), 2) for reverse in (0, 1)]
CONDITIONS = list(product(range(3), range(12), range(-1, 8)))


def dispatch(rule, x):
    a, b, rev = RULES[rule]
    return int(x[a] ^ x[b] ^ rev)


def call(pair, rule, x, t, fix=None):
    return data.base.observe(pair, dispatch(rule, x), t, fix)


def report():
    pairs = data.identical.pairs()
    prior = []
    current = []
    checked = []
    stored = []
    for pair in pairs:
        for example in (1, 2, 4):
            left, right = [data.base.observe(pair, i, example) for i in range(2)]
            if not left or left != right:
                raise ValueError("Causes distinguishable", pair[0][0], example)
    for k, r, broken in CONDITIONS:
        pair = pairs[k]
        past = [call(pair, r, x, 1) for x in OBSERVED]
        check = [call(pair, r, x, 1, 0) for x in OBSERVED]
        for x, y in zip(OBSERVED, check, strict=True):
            if bool(y) == bool(call(pair, r, x, 1, 1)):
                raise ValueError("Non-diagnostic intervention")
        history = np.array(check) == ""
        if broken >= 0:
            history[broken] = not history[broken]
        stored.append(history)
        prior.append(past)
        checked.append(check)
        current.append([call(pair, r, x, 2) for x in QUERIES])
    return {
        "run": 6136,
        "registration": REG,
        "source": PINS[6110],
        "layout": "Three operational pairs, twelve hidden assignments, clean then eight single saved-bit errors. Stored bits encode first-field success. Original checks are audit-only. No current repair or probe outcomes.",
    }, {
        "old": OBSERVED,
        "query": QUERIES,
        "past": np.array(prior),
        "current": np.array(current),
        "auditReceipt": np.array(checked),
        "stored": np.array(stored),
        "names": np.array([[op[0] for op in pairs[k]] for k, _, _ in CONDITIONS]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
