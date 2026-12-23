"""R9155. Read a bilingual report with a signed linear-attention query."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaypairedloss_data as earlier
from rtm_prefix_locks import PINS
from rtm_repair_memodayreroute_data import build

REG = "e134ceb8c5ebd5a60de12d89742ac5bd3bec3edc"
NAMES = ("data", "train", "fit", "qwen", "policy", "score", "verify")
ARMS = (
    "internal",
    "erased",
    "bypass",
    "sameBypass",
    "direct16",
    "directAttention",
    "direct17",
    "directJoint",
    "odd",
)


def file(n, label):
    if n not in range(9155, 9162) or label != NAMES[n - 9155]:
        raise ValueError("Unknown signed query stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayquerysign-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9155]), PINS[n])


def order():
    return np.random.default_rng(915501).permuted(
        np.tile(np.arange(4), (64, 1)), axis=1
    )


def labels():
    return (order() % 2 == 0).astype(int)


def experience():
    rng = np.random.default_rng(915502)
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
    from rtm_repair_memodayquerysign_first import ROWS as first
    from rtm_repair_memodayquerysign_second import ROWS as second

    history = earlier.old.read(9117)
    seen = set()
    for batch in (history, earlier.old.read(9119), earlier.read(9144)):
        for a in batch.values():
            if a.dtype.kind == "U":
                seen.update(a.flat)
    docs = first + second
    bank = build(docs, seen)
    bank["reports"] = np.array(docs).reshape(64, 8)[np.arange(64)[:, None], 2 + order()]
    training = {"train_" + k: history[k][1] for k in ("questions", "reports")}
    return {
        "run": 9155,
        "registration": REG,
        "sources": [PINS[n] for n in (9117, 9119, 9144)],
        "seeds": [915501, 915502],
        "layout": "B training only. Exclusive toy loan and night garden test reports. Two-step individual evidence and revisions by historical pair, language and tenant.",
    }, bank | training | experience() | {"labels": history["labels"][1]}


if __name__ == "__main__":
    io.save(file(9155, "data"), *report())
