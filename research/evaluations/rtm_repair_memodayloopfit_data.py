"""R9737. Independent contexts to test bounded refinement."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayconfirmradius_data as prev
from rtm_prefix_locks import PINS

REG = "83430459aeeab85d9dc898a976660a249d5caddc"
NAMES = (
    "data",
    "measure",
    "policy",
    "qtrain",
    "gtrain",
    "qwen",
    "gemma",
    "seal",
    "score",
    "verify",
    "cost",
    "check",
)
ARMS = (
    "three",
    "two",
    "threeX",
    "threeZ",
    "oneX",
    "oneZ",
    "one",
    "off",
    "half",
    "independent",
    "reverse",
    "past",
    "twoX",
    "twoZ",
    "reset",
    "plainX",
    "plainZ",
    "post",
)
TIMED_IDS = (0, 1, 2, 3, 4, 5, 6, 9, 12, 13)
TIMED = tuple(ARMS[k] for k in TIMED_IDS)


def file(n, label):
    if n not in range(9737, 9749) or label != NAMES[n - 9737]:
        raise ValueError("Invalid feedback stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayloopfit-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9737]), PINS[n])


def meta(n, sources, layout, **extra):
    return dict(
        run=n,
        registration=REG,
        sources=[PINS[k] for k in sources],
        layout=layout,
        **extra,
    )


def report():
    from rtm_repair_memodayloopfit_puppets import ROWS as puppets
    from rtm_repair_memodayloopfit_reef import ROWS as reef

    sources, out = prev.prev.prepare(
        np.asarray(reef + puppets), [(prev.prev, 9693), (prev, 9716)], 973701
    )
    return meta(
        9737,
        sources,
        "16 reef and puppet theatre contexts in Korean and English, each with literal or paraphrased questions.",
        seed=973701,
    ), out


if __name__ == "__main__":
    io.save(file(9737, "data"), *report())
