"""R9192. A single source binding before a later bilingual question."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayquerysign_data as prev
import rtm_repair_memodayresidualsign_data as former
from rtm_prefix_locks import PINS

REG = "40b86568a70b544161a605b04bc8e25f49921141"
NAMES = ("data", "train", "fit", "qwen", "policy", "score", "verify")
ARMS = (
    "internal20",
    "erased",
    "internal18",
    "direct17",
    "direct18",
    "direct20",
    "selected",
    "joint",
    "late",
)


def file(n, label):
    if n not in range(9192, 9199) or label != NAMES[n - 9192]:
        raise ValueError("Unknown later-reading stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaylater-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9192]), PINS[n])


def pair(labels, seed):
    if (
        labels.shape != (64, 4)
        or not np.isin(labels, (0, 1)).all()
        or not (labels.sum(1) == 2).all()
    ):
        raise ValueError("Two positive and two negative reports required")
    rng = np.random.default_rng(seed)
    order = np.empty((64, 4, 2), np.int8)
    for i, row in enumerate(labels):
        ring = np.concatenate(
            [rng.permutation(np.flatnonzero(row == y)) for y in (1, 0)]
        )
        order[i] = np.column_stack((ring, np.roll(ring, -1)))[rng.permutation(4)]
    return order


def labels():
    bits = np.tile([1, 0, 1, 0], (64, 1))
    return bits[np.arange(64)[:, None, None], pair(bits, 919202)]


def training():
    old = prev.read(9155)
    pos = pair(old["labels"], 919201)
    ix = np.arange(64)[:, None, None]
    return {
        "train_reports": old["train_reports"][ix, pos],
        "train_questions": old["train_questions"],
        "labels": old["labels"][ix, pos],
    }


def experience():
    rng = np.random.default_rng(919203)
    code = rng.choice(10**6, size=(32, 2), replace=False)
    rule = rng.integers(2, size=32)
    left = np.tile(code[None], (2, 1, 1)).repeat(2, axis=1)
    choice = rng.integers(2, size=(2, 32, 1)) ^ np.arange(2)
    action = choice ^ rule[None, :, None] ^ np.arange(2)[:, None, None]
    right = np.stack([code[np.arange(32)[None, :, None], choice], action], axis=-1)
    bad = np.concatenate(
        [start + rng.choice(16, size=8, replace=False) for start in (0, 16)]
    )
    damaged = right.copy()
    damaged[:, bad, :, 1] ^= 1
    return {"left": left, "right": np.stack([right, damaged, right]).repeat(2, axis=2)}


def report():
    from rtm_repair_memodaylater_first import ROWS as first
    from rtm_repair_memodaylater_second import ROWS as second

    rows = np.array(first + second)
    if (
        rows.shape != (32, 2, 8)
        or np.unique(rows).size != 512
        or np.any(np.char.strip(rows) == "")
    ):
        raise ValueError("Expected 512 unique strings")
    for bank in (prev.read(9155), former.read(9178)):
        if any(
            set(a.flat) & set(rows.flat) for a in bank.values() if a.dtype.kind == "U"
        ):
            raise ValueError("Reused prompts")
    rows = rows.reshape(64, 8)
    pos = pair(np.tile([1, 0, 1, 0], (64, 1)), 919202)
    return {
        "run": 9192,
        "registration": REG,
        "sources": [PINS[n] for n in (9155, 9178)],
        "seeds": [919201, 919202, 919203],
        "layout": "A and B each see all four reports once per language and policy. Equal numbers of agreement and conflict. Only B-training-set targets are in this file. Astronomy and seed library test questions follow a single marker. Opposite tenant rules in three phases.",
    }, training() | experience() | {
        "questions": rows[:, 1],
        "reports": rows[np.arange(64)[:, None, None], 2 + pos],
    }


if __name__ == "__main__":
    io.save(file(9192, "data"), *report())
