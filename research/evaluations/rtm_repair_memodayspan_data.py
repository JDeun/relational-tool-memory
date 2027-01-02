"""R9206. Two unseen bilingual policy domains, with balanced sources."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaylater_data as prev
from rtm_prefix_locks import PINS

REG = "377e26ff631bc40a98fc4ba3f286597ee248b325"
NAMES = ("data", "train", "fit", "qwen", "policy", "score", "verify")
ARMS = (
    "internal",
    "erased",
    "direct16",
    "direct17",
    "pooled",
    "concat",
    "input",
    "late",
)


def file(n, label):
    if n not in range(9206, 9213) or label != NAMES[n - 9206]:
        raise ValueError("Unknown span reader stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayspan-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9206]), PINS[n])


def experience():
    rng = np.random.default_rng(920602)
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
    order = prev.pair(y, 920601)
    return order, y[np.arange(64)[:, None, None], order]


def report():
    from rtm_repair_memodayspan_museum import ROWS as museum
    from rtm_repair_memodayspan_studio import ROWS as studio

    rows = np.asarray(museum + studio)
    if (
        rows.shape != (32, 2, 5)
        or np.unique(rows).size != 320
        or np.any(np.char.strip(rows) == "")
    ):
        raise ValueError("Expected 320 different questions and reports")
    if any(
        set(rows.flat) & set(x.flat)
        for x in prev.read(9192).values()
        if x.dtype.kind == "U"
    ):
        raise ValueError("Repeated sentence")
    rows = rows.reshape(64, 5)
    order, _ = pairing()
    return {
        "run": 9206,
        "registration": REG,
        "sources": [PINS[9192]],
        "seeds": [920601, 920602],
        "layout": "Museum then recording studio. EN/KO slots; each report occurs once at each source. No held-out labels used for training.",
    }, experience() | {
        "questions": rows[:, 0],
        "reports": rows[np.arange(64)[:, None, None], 1 + order],
    }


if __name__ == "__main__":
    io.save(file(9206, "data"), *report())
