"""R9716. Unseen sundial and kite panels for the paired-state test."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayhinge_data as prev
from rtm_prefix_locks import PINS

REG = "dc532303d993ca8faac59108e32fe40dd10b7587"
NAMES = (
    "data",
    "measure",
    "policy",
    "qwen",
    "gemma",
    "seal",
    "score",
    "verify",
    "cost",
    "check",
)
ARMS = prev.ARMS
TIMED = prev.TIMED


def file(n, label):
    if n not in range(9716, 9726) or label != NAMES[n - 9716]:
        raise ValueError("Invalid confirmation stage")
    return (
        io.ROOT
        / f"rtm-autoresearch-{n}-prefix-repair-memodayconfirmradius-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9716]), PINS[n])


def meta(n, sources, layout, **extra):
    return dict(
        run=n,
        registration=REG,
        sources=[PINS[k] for k in sources],
        layout=layout,
        **extra,
    )


def report():
    from rtm_repair_memodayconfirmradius_kites import ROWS as kites
    from rtm_repair_memodayconfirmradius_sundial import ROWS as sundial

    sources, out = prev.prepare(np.asarray(sundial + kites), [(prev, 9693)], 971601)
    return meta(
        9716,
        sources,
        "16 sundial and kite contexts in Korean and English, each with literal or paraphrased questions.",
        seed=971601,
    ), out


if __name__ == "__main__":
    io.save(file(9716, "data"), *report())
