"""R9223. Two unseen bilingual policy domains, with balanced sources."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayspan_data as old
from rtm_prefix_locks import PINS

REG = "2d32ab150b7a56b0e7cdc60dee790d48fbf110b9"
NAMES = ("data", "train", "fit", "qwen", "policy", "score", "verify")
ARMS = (
    "gate",
    "off",
    "reverse",
    "erased",
    "concat",
    "post",
    "swap",
    "alone",
    "add",
    "pooled",
)


def file(n, label):
    if n not in range(9223, 9230) or label != NAMES[n - 9223]:
        raise ValueError("Unknown gate stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaygate-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9223]), PINS[n])


def experience(seed=922302):
    rng = np.random.default_rng(seed)
    code = rng.choice(10**6, size=(32, 2), replace=False)
    rule = rng.integers(2, size=32)
    left = np.tile(code[None], (2, 1, 1)).repeat(2, axis=1)
    choice = rng.integers(2, size=(2, 32, 1)) ^ np.arange(2)
    action = choice ^ rule[None, :, None] ^ np.arange(2)[:, None, None]
    right = np.stack([code[np.arange(32)[None, :, None], choice], action], axis=-1)
    bad = np.concatenate(
        [start + rng.choice(16, size=8, replace=False) for start in (0, 16)]
    )
    changed = right.copy()
    changed[:, bad, :, 1] ^= 1
    return {"left": left, "right": np.stack([right, changed, right]).repeat(2, axis=2)}


def pairing():
    y = np.tile([1, 0, 1, 0], (64, 1))
    order = old.prev.pair(y, 922301)
    return order, y[np.arange(64)[:, None, None], order]


def report():
    from rtm_repair_memodaygate_inn import ROWS as inn
    from rtm_repair_memodaygate_orchestra import ROWS as orchestra

    rows = np.asarray(orchestra + inn)
    if (
        rows.shape != (32, 2, 5)
        or np.unique(rows).size != 320
        or np.any(np.char.strip(rows) == "")
    ):
        raise ValueError("Expected 320 different questions and reports")
    if any(
        set(rows.flat) & set(x.flat)
        for prev in (old.prev.read(9192), old.read(9206))
        for x in prev.values()
        if x.dtype.kind == "U"
    ):
        raise ValueError("Repeated sentence")
    rows = rows.reshape(64, 5)
    order, _ = pairing()
    return {
        "run": 9223,
        "registration": REG,
        "sources": [PINS[9192], PINS[9206]],
        "seeds": [922301, 922302],
        "layout": "Orchestra then inn. EN/KO slots; each report occurs once at each source. No held-out labels used for training.",
    }, experience() | {
        "questions": rows[:, 0],
        "reports": rows[np.arange(64)[:, None, None], 1 + order],
    }


if __name__ == "__main__":
    io.save(file(9223, "data"), *report())
