"""R9518. New bilingual reports for frozen, paired full-depth inference."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayfocuspair_data as focus
from rtm_prefix_locks import PINS

REG = "0c20e0ef4c6a6e683a854fe34e2f4905f13c4041"
NAMES = (
    "data",
    "measure",
    "plan",
    "qwen",
    "gemma",
    "policy",
    "score",
    "verify",
    "cost",
    "check",
)


def file(n, label):
    if n not in range(9518, 9528) or label != NAMES[n - 9518]:
        raise ValueError("Unexpected stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayearlygate-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9518]), PINS[n])


ARMS = (
    "early",
    "tail",
    "off",
    "gateX",
    "gateZ",
    "avgX",
    "avgZ",
    "open",
    "reverse",
    "old",
)


def report():
    import rtm_repair_memodayjointread_data as last
    import rtm_repair_memodaytailpair_data as last_pair
    import rtm_repair_memodaytwinnative_data as prior
    from rtm_repair_memodayearlygate_parcel import ROWS as parcel
    from rtm_repair_memodayearlygate_rehearsal import ROWS as rehearsal

    rows = np.asarray(rehearsal + parcel)
    questions, reports = focus.flatten(rows)
    for bank in (
        focus.read(9267),
        last.pair.transfer.fresh.read(9316),
        last.pair.transfer.read(9323),
        last.pair.read(9365),
        last.previous.read(9386),
        last.read(9435),
        prior.read(9457),
        last_pair.read(9482),
    ):
        if any(
            set(rows.flat) & set(val.flat)
            for k, val in bank.items()
            if k.endswith(("questions", "reports"))
        ):
            raise ValueError("Duplicate text across panels")
    return {
        "run": 9518,
        "registration": REG,
        "sources": [PINS[i] for i in (9267, 9316, 9323, 9365, 9386, 9435, 9457, 9482)],
        "seed": 951801,
        "layout": "Eight rehearsal and eight parcel contexts, each with two questions, two languages and four reports. No history or reliability labels.",
    }, {"questions": questions, "reports": reports, "index": focus.edges(951801)}


if __name__ == "__main__":
    io.save(file(9518, "data"), *report())
