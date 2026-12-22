"""R8293. Cross which request comes first with which one may use memory."""

import re
from collections import Counter

import numpy as np
import rtm_repair_memopair_data as p

io, PINS, MODELS = p.io, p.PINS, p.MODELS
REG = "dca8428c4a3e5aa1404385f64003608f03976868"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memobindroles-{label}.json"


DEST = file(8293, "data")


def words(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def validate(table, n):
    if table.shape != (2, n, 2, 2) or len(set(table.flat)) != 8 * n:
        raise ValueError("Incorrect template count")
    for t in table.reshape(-1, 2, 2):
        for s in t.flat:
            if (
                Counter(words(s)) != Counter(words(t[0, 0]))
                or len(s.split(". ")) != 2
                or not s.endswith(".")
            ):
                raise ValueError("Clauses and vocabulary must match")
        for k in range(2):
            if t[0, k][:-1].split(". ") != t[1, k][:-1].split(". ")[::-1]:
                raise ValueError("Order is not crossed")


def plan(table, group, seed):
    rng = np.random.default_rng(seed)
    template = (rng.permutation(64) % table.shape[1])[group % 64]
    row, key = divmod(rng.permutation(512), 4)
    order, enable = divmod(key, 2)
    label = np.column_stack((1 - 2 * order, 2 * (enable ^ order) - 1))
    return row, label, table[group[row] // 64, template[row], order, enable]


def report():
    from rtm_repair_memobindroles_evaltext import EVAL
    from rtm_repair_memobindroles_traintext import TRAIN
    from rtm_repair_memorevoke_text import TEST as e0
    from rtm_repair_memorevoke_text import TRAIN as t0

    train, test = np.array(TRAIN), np.array(EVAL)
    validate(train, 16)
    validate(test, 12)
    if set(map(words, train.flat)) & set(map(words, test.flat)) or set(
        map(words, test.flat)
    ) & set(map(words, np.array([t0, e0]).flat)):
        raise ValueError("Repeated test directive")
    original = io.load(p.old.old.DEST, PINS[8167])
    base = io.load(p.DEST, PINS[8272])
    order, _ = p.pairs(original)
    out = {}
    for j, (part, table, idx) in enumerate(
        [("train", train, np.arange(128)), ("test", test, order)]
    ):
        group = 8 * original["group"][idx] + original["kind"][idx]
        np.testing.assert_array_equal(np.sort(group), np.arange(128))
        np.testing.assert_array_equal(
            base["language"][128 * j : 128 * j + 128], group // 64
        )
        row, label, text = plan(table, group, 829301 + j)
        out[part + "Index"] = row
        out[part + "Text"] = text
        if not j:
            out["labels"] = label
    return {
        "run": 8293,
        "registration": REG,
        "sources": [PINS[8167], PINS[8272]],
        "layout": "Four independent presentations per request. Held-out roles absent. Labels are signed first-clause targets, request recency then permission.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
