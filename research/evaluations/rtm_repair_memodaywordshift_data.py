"""R9540. Freeze bilingual paraphrases, edge order and the unchanged lexical cue."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayclausegate_data as cue
import rtm_repair_memodayfocuspair_data as focus
from rtm_prefix_locks import PINS

REG = "a5b6905cc6e6b79b9ac8e4aacc86ad21c7b5efe1"
NAMES = ("data", "measure", "qwen", "gemma", "policy", "score", "verify")
ARMS = (
    "switch",
    "cue",
    "fit",
    "switchX",
    "switchZ",
    "avgX",
    "avgZ",
    "cueZ",
    "reverse",
    "old",
)


def file(n, label):
    if n not in range(9540, 9547) or label != NAMES[n - 9540]:
        raise ValueError("Unknown response selection stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaywordshift-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9540]), PINS[n])


def report():
    from rtm_repair_memodaywordshift_archive import ROWS as archive
    from rtm_repair_memodaywordshift_garden import ROWS as garden

    rows = np.asarray(archive + garden)
    questions, reports = focus.flatten(rows)
    for bank in (cue.e.read(9518), cue.previous.read(9482), focus.read(9267)):
        if any(
            set(rows.flat) & set(v.flat)
            for k, v in bank.items()
            if k.endswith(("questions", "reports"))
        ):
            raise ValueError("Repeated question or report")
    data = {"questions": questions, "reports": reports, "index": focus.edges(954001)}
    data["hint"] = cue.decisions(data)
    return {
        "run": 9540,
        "registration": REG,
        "sources": [PINS[k] for k in (9267, 9482, 9518, 9536)],
        "seed": 954001,
        "layout": "Eight archive and eight gardening contexts with paraphrased questions. R9536 two-character cue. No history.",
    }, data


if __name__ == "__main__":
    io.save(file(9540, "data"), *report())
