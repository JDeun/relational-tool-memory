"""R6376. Which interaction identities can one-bit interventions distinguish?"""

from itertools import combinations

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "80dc238cec9b9d460af0a437b0769e3766d15f84"
UNIT = np.eye(4, dtype=int)
PAIR = np.asarray([a + b for a, b in combinations(UNIT, 2)])
METHODS = ("none", "fromZero", "fromOne", "both")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-cause-{label}.json"


DEST = file(6376, "support")


def rule(bits, kind, mask, reverse):
    v = np.asarray(bits) @ mask.T
    return np.where(kind == 2, v == 2, v % 2) ^ reverse


def catalogue():
    mask = np.concatenate([UNIT, PAIR, PAIR]).repeat(2, axis=0)
    kind = np.repeat(np.arange(3), [8, 12, 12])
    reverse = np.arange(32) % 2
    return kind, mask, reverse


def report():
    kind, mask, rev = catalogue()
    questions = np.concatenate([UNIT, 1 - UNIT])
    answers = rule(questions, kind, mask, rev)
    counts = []
    for rows in (slice(4), slice(4, None), slice(None)):
        codes = answers[rows, kind == 2].T
        counts.append(
            [len(np.unique(codes[::2], axis=0)), len(np.unique(codes, axis=0))]
        )
    np.testing.assert_array_equal(counts, [[1, 2], [6, 6], [6, 12]])
    return {
        "run": 6376,
        "registration": REG,
        "source": PINS[6373],
        "layout": "Each column is one rule with a polarity. Distinct signatures for all four zero-start, all four one-start and all eight questions. Columns of counts fix polarity or vary it.",
    }, {
        "kind": kind,
        "mask": mask,
        "reverse": rev,
        "questions": questions,
        "answers": answers,
        "counts": np.asarray(counts),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
