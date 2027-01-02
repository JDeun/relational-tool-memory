"""R9178. Two new institutions per report in ferry and tailoring services."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayquerysign_data as prev
from rtm_prefix_locks import PINS
from rtm_repair_memodayreroute_data import build

REG = "3e3dd4f2419a411edc8e72b6ec449331decba0ed"
NAMES = ("data", "train", "fit", "qwen", "policy", "score", "verify")
ARMS = (
    "center",
    "erased",
    "zero",
    "query",
    "late",
    "x",
    "v",
    "y",
    "joint",
    "odd",
    "folded",
    "identity",
)


def file(n, label):
    if n not in range(9178, 9185) or label != NAMES[n - 9178]:
        raise ValueError("Unknown residual sign stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayresidualsign-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9178]), PINS[n])


def order():
    return np.random.default_rng(917801).permuted(
        np.tile(np.arange(4), (64, 1)), axis=1
    )


def labels():
    return (order() % 2 == 0).astype(int)


def experience():
    rng = np.random.default_rng(917802)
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
    from rtm_repair_memodayresidualsign_first import ROWS as first
    from rtm_repair_memodayresidualsign_second import ROWS as second

    history = prev.earlier.old.read(9117)
    seen = set()
    for batch in (
        history,
        prev.earlier.old.read(9119),
        prev.earlier.read(9144),
        prev.read(9155),
    ):
        for a in batch.values():
            if a.dtype.kind == "U":
                seen.update(a.flat)
    docs = first + second
    bank = build(docs, seen)
    bank["reports"] = np.array(docs).reshape(64, 8)[np.arange(64)[:, None], 2 + order()]
    training = {"train_" + k: history[k][1] for k in ("questions", "reports")}
    return {
        "run": 9178,
        "registration": REG,
        "sources": [PINS[n] for n in (9117, 9119, 9144, 9155)],
        "seeds": [917801, 917802],
        "layout": "B training only. Exclusive ferry terminal and tailoring test reports. Two-step individual evidence and revisions by historical pair, language and tenant.",
    }, bank | training | experience() | {"labels": history["labels"][1]}


if __name__ == "__main__":
    io.save(file(9178, "data"), *report())
