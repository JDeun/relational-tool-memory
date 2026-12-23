"""R9386. New bilingual domains and frozen train/test interfaces."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayconfidencelog_fit as log
import rtm_repair_memodayconfidencepair_data as pair
from rtm_prefix_locks import PINS

REG = "63f1ea15c96f5336712f065904d5a9df1014c46b"
NAMES = [
    "data",
    "trainq",
    "traing",
    "fit",
    "qwen",
    "gemma",
    "policy",
    "score",
    "verify",
]


def file(n, label):
    if n not in range(9386, 9395) or label != NAMES[n - 9386]:
        raise ValueError("Invalid memodaymixfit stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaymixfit-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9386]), PINS[n])


ARMS = (
    "inside",
    "avgX",
    "avgZ",
    "avgProduct",
    "insideOnZ",
    "zOnInside",
    "legacy",
    "legacySoftHz",
    "x",
    "z",
    "hz",
    "off",
    "newOff",
)


def evidence():
    return log.read(9363)


def report():
    from rtm_repair_memodaymixfit_garden import ROWS as garden
    from rtm_repair_memodaymixfit_studio import ROWS as studio

    rows = np.asarray(garden + studio)
    if (
        rows.shape != (16, 2, 6)
        or len(set(rows.flat)) != 192
        or len(garden) != 8
        or not all(t.strip() for t in rows.flat)
    ):
        raise ValueError("Expected two unique bilingual domains")
    focus = pair.focus
    for prior in (
        focus.read(9267),
        pair.transfer.fresh.read(9316),
        pair.transfer.read(9323),
        pair.read(9365),
    ):
        if any(
            set(v.flat).intersection(rows.flat)
            for k, v in prior.items()
            if k.endswith(("questions", "reports"))
        ):
            raise ValueError("Reused test or training text")
    questions, reports = focus.flatten(rows)
    return {
        "run": 9386,
        "registration": REG,
        "sources": [PINS[n] for n in (9267, 9316, 9323, 9365)],
        "seeds": [938601, 938602],
        "layout": "Eight botanical garden and eight pottery contexts. New report graph and hook-only history.",
    }, focus.experience(938602) | {
        "questions": questions,
        "reports": reports,
        "index": focus.edges(938601),
    }


if __name__ == "__main__":
    io.save(file(9386, "data"), *report())
