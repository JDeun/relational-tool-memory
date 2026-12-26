"""R9550. Freeze bilingual build and equipment reports for the learned writer."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayclausegate_data as cue
import rtm_repair_memodayfocuspair_data as focus
from rtm_prefix_locks import PINS

REG = "ba968924448f54bbdc1fb77827a4188a0ecffcb4"
NAMES = (
    "data",
    "measure",
    "plan",
    "qtrain",
    "gtrain",
    "qwen",
    "gemma",
    "policy",
    "score",
    "verify",
    "cost",
    "check",
)
ARMS = (
    "adapt",
    "plain",
    "off",
    "learnX",
    "learnZ",
    "avgX",
    "avgZ",
    "post",
    "reverse",
    "old",
)


def file(n, label):
    if n not in range(9550, 9562) or label != NAMES[n - 9550]:
        raise ValueError("Unknown response selection stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaywriter-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9550]), PINS[n])


def report():
    import rtm_repair_memodaywordshift_data as w
    from rtm_repair_memodaywriter_build import ROWS as build
    from rtm_repair_memodaywriter_lab import ROWS as lab

    rows = np.asarray(build + lab)
    questions, reports = focus.flatten(rows)
    for bank in (
        w.read(9540),
        cue.e.read(9518),
        cue.previous.read(9482),
        focus.read(9267),
    ):
        if any(
            set(rows.flat) & set(v.flat)
            for k, v in bank.items()
            if k.endswith(("questions", "reports"))
        ):
            raise ValueError("Repeated question or report")
    return {
        "run": 9550,
        "registration": REG,
        "sources": [PINS[k] for k in (9267, 9482, 9518, 9540)],
        "seed": 955001,
        "layout": "Eight continuous integration and eight workshop equipment contexts with two questions and two languages. No history.",
    }, {"questions": questions, "reports": reports, "index": focus.edges(955001)}


if __name__ == "__main__":
    io.save(file(9550, "data"), *report())
