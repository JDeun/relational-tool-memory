"""R8287. Reverse the scope of a memory instruction within each request."""

import re
from collections import Counter

import numpy as np
import rtm_repair_memopair_data as p

io, PINS, MODELS = p.io, p.PINS, p.MODELS
REG = "0c0c70d6394c229336400d315411512dd5bf0831"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memorevoke-{label}.json"


DEST = file(8287, "data")


def plan(language, table, seed):
    if table.shape != (2, 4, 2) or len(set(table.flat)) != 16:
        raise ValueError("Instruction set")
    for a, b in table.reshape(-1, 2):
        if Counter(re.findall(r"\w+", a.lower())) != Counter(
            re.findall(r"\w+", b.lower())
        ):
            raise ValueError("Vocabulary mismatch")
    rng = np.random.default_rng(seed)
    template = np.empty(128, int)
    for lang in (0, 1):
        template[language == lang] = rng.permutation(64) % 4
    idx, flag = divmod(rng.permutation(256), 2)
    return idx, flag, template, table[language[idx], template[idx], flag]


def report():
    from rtm_repair_memorevoke_text import TEST, TRAIN

    d = io.load(p.DEST, PINS[8272])
    result = {}
    if set(np.array(TRAIN).flat) & set(np.array(TEST).flat):
        raise ValueError("Overlap")
    for j, (key, table) in enumerate([("train", TRAIN), ("test", TEST)]):
        idx, y, _, text = plan(
            d["language"][128 * j : 128 * (j + 1)], np.asarray(table), 828701 + j
        )
        result[key + "Index"] = idx
        result[key + "Text"] = text
        if not j:
            result["labels"] = y
    return {
        "run": 8287,
        "registration": REG,
        "sources": [PINS[8272]],
        "layout": "Test permission flags omitted. Each request is presented twice, separately shuffled. Only training labels are provided.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
