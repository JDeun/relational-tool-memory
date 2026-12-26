"""R9536. Frozen surface cues for the old and new question panels."""

import re

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayearlygate_data as e
import rtm_repair_memodaytailpair_data as previous
from rtm_prefix_locks import PINS

REG = "4b0866b3a359aef9f341c44603cbfcbaf92e4af1"
NAMES = ("data", "policy", "score", "verify")
ARMS = (
    "cued",
    "early",
    "off",
    "cuedX",
    "cuedZ",
    "avgX",
    "avgZ",
    "cuedTail",
    "reverse",
    "old",
)


def file(n, label):
    if n not in range(9536, 9540) or label != NAMES[n - 9536]:
        raise ValueError("Unknown surface cue stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayclausegate-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9536]), PINS[n])


def grams(text):
    s = "".join(c for c in text.lower() if c.isalnum())
    return {s[i : i + 2] for i in range(len(s) - 1)}


def cue(question, left, right):
    a, b = [re.split(r"(?<=[.!?])\s+", text.strip()) for text in (left, right)]
    if len(a) != 2 or len(b) != 2 or (a[0] == b[0]) == (a[1] == b[1]):
        return 0
    common = int(a[1] == b[1])
    fixed = grams(question)
    change = max(len(fixed & grams(row[1 - common])) for row in (a, b))
    same = len(fixed & grams(a[common]))
    return int(change > same) - int(change < same)


def decisions(bank):
    out = np.zeros((64, 4), np.int8)
    for j, i in np.ndindex(out.shape):
        a, b = bank["reports"][j, bank["index"][j, i]]
        question = bank["questions"][j]
        out[j, i] = cue(question, a, b)
        if out[j, i] != cue(question, b, a):
            raise ValueError("Order-dependent decision")
    return out.reshape(16, 16)


def report():
    return {
        "run": 9536,
        "registration": REG,
        "sources": [PINS[n] for n in (9482, 9518)],
        "layout": "Bigrams shared with changed clause vs unchanged clause. -1 close, 0 defer to learned detector, +1 open. Panel, context and item. No truth, priors or reader outputs.",
    }, {"hint": np.stack([decisions(previous.read(9482)), decisions(e.read(9518))])}


if __name__ == "__main__":
    io.save(file(9536, "data"), *report())
