"""R9749. Text and training labels only. Test labels are joined after the seal."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "7f69a019e8644942bd51de4fc8cca008d5eb4787"
NAMES = ("data", "measure", "policy", "train", "eval", "seal", "score", "cost", "check")
ARMS = (
    "rtm",
    "base",
    "directX",
    "directZ",
    "post",
    "reverse",
    "past",
    "noRelation",
    "zero",
)
TIMED = ARMS[:5]


def file(n, label):
    if n not in range(9749, 9758) or label != NAMES[n - 9749]:
        raise ValueError("Invalid feedback stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaydory-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9749]), PINS[n])


def meta(n, sources, layout, **extra):
    return dict(
        run=n,
        registration=REG,
        sources=[PINS[k] for k in sources],
        layout=layout,
        **extra,
    )


def report():
    from rtm_repair_memodaydory_text import TEST, TRAIN
    from rtm_repair_memodayfocuspair_data import edges, labels

    train, test = map(np.asarray, (TRAIN, TEST))
    assert train.shape == test.shape == (8, 2, 6)
    assert np.unique([train, test]).size == 192
    a, b = edges(974901), edges(974902)
    return meta(
        9749,
        [],
        "Two disjoint bilingual panels. Only the training answers are materialized.",
        seeds=[974901, 974902],
    ), {
        "train": train,
        "test": test,
        "train_index": a[:32],
        "index": b[:32],
        "y": labels(a)[:32].reshape(256).astype(np.float32),
    }


if __name__ == "__main__":
    io.save(file(9749, "data"), *report())
