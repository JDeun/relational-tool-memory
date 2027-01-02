"""R9482. New bilingual reports for frozen, paired full-depth inference."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayfocuspair_data as focus
from rtm_prefix_locks import PINS

REG = "870521d56668cd4e8f9019a9c7f3fff247e0f97f"
NAMES = [
    "data",
    "measure",
    "qtrain",
    "gtrain",
    "fit",
    "qwen",
    "gemma",
    "policy",
    "score",
    "verify",
]


def file(n, label):
    if n not in range(9482, 9492) or label != NAMES[n - 9482]:
        raise ValueError("Unexpected stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytailpair-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9482]), PINS[n])


ARMS = (
    "shift",
    "post",
    "off",
    "linear",
    "probability",
    "hard",
    "avgX",
    "avgZ",
    "reverse",
    "old",
)


def report():
    import rtm_repair_memodayjointread_data as last
    import rtm_repair_memodaytwinnative_data as prior
    from rtm_repair_memodaytailpair_archive import ROWS as archive
    from rtm_repair_memodaytailpair_bikeshop import ROWS as bikeshop

    rows = np.asarray(archive + bikeshop)
    questions, reports = focus.flatten(rows)
    for bank in (
        focus.read(9267),
        last.pair.transfer.fresh.read(9316),
        last.pair.transfer.read(9323),
        last.pair.read(9365),
        last.previous.read(9386),
        last.read(9435),
        prior.read(9457),
    ):
        if any(
            set(rows.flat) & set(val.flat)
            for k, val in bank.items()
            if k.endswith(("questions", "reports"))
        ):
            raise ValueError("Duplicate text across panels")
    return {
        "run": 9482,
        "registration": REG,
        "sources": [PINS[i] for i in (9267, 9316, 9323, 9365, 9386, 9435, 9457)],
        "seed": 948201,
        "layout": "Eight archive and eight bikeshop contexts, each with two questions, two languages and four reports. No history or reliability labels.",
    }, {"questions": questions, "reports": reports, "index": focus.edges(948201)}


if __name__ == "__main__":
    io.save(file(9482, "data"), *report())
