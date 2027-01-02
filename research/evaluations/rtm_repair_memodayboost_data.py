"""R9570. Freeze bilingual spreadsheet and transit reports for the learned writer."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayclausegate_data as cue
import rtm_repair_memodayfocuspair_data as focus
from rtm_prefix_locks import PINS

REG = "ce9fc08f34cbb55ab7fdfcbc95d58de62c3b66d3"
NAMES = (
    "data",
    "measure",
    "qwen",
    "gemma",
    "policy",
    "score",
    "verify",
    "cost",
    "check",
)
PATHS = ("adaptive", "plain", "off", "learnX", "learnZ", "avgX", "avgZ", "post")
ARMS = (
    "double",
    "hard",
    "off",
    "doubleX",
    "doubleZ",
    "doubleAvgX",
    "doubleAvgZ",
    "doublePost",
    "reverse",
    "old",
    "round",
    "hardX",
    "hardZ",
    "hardAvgX",
    "hardAvgZ",
    "hardPost",
    "doublePlain",
    "hardPlain",
    "last",
    "roundX",
    "roundZ",
    "roundAvgX",
    "roundAvgZ",
    "roundPost",
    "roundPlain",
)


def file(n, label):
    if n not in range(9570, 9579) or label != NAMES[n - 9570]:
        raise ValueError("Unknown response selection stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayboost-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9570]), PINS[n])


def report():
    import rtm_repair_memodaywordshift_data as w
    import rtm_repair_memodaywriter_data as train
    from rtm_repair_memodayboost_table import ROWS as table
    from rtm_repair_memodayboost_transit import ROWS as transit

    rows = np.asarray(table + transit)
    questions, reports = focus.flatten(rows)
    for bank in (
        train.read(9550),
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
        "run": 9570,
        "registration": REG,
        "sources": [PINS[k] for k in (9267, 9482, 9518, 9540, 9550)],
        "seed": 957001,
        "layout": "Eight spreadsheet and eight transit contexts with two questions and two languages. No history.",
    }, {"questions": questions, "reports": reports, "index": focus.edges(957001)}


if __name__ == "__main__":
    io.save(file(9570, "data"), *report())
