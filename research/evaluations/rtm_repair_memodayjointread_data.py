"""R9435. New bilingual domains and frozen train/test interfaces."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayconfidencepair_data as pair
import rtm_repair_memodaymixfit_data as previous
from rtm_prefix_locks import PINS

REG = "af19cdbfdecd592fa6e1a71146f0209e60fb7ac9"
NAMES = ["data", "fit", "qwen", "gemma", "policy", "score", "verify"]


def file(n, label):
    if n not in range(9435, 9442) or label != NAMES[n - 9435]:
        raise ValueError("Invalid memodayjointread stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayjointread-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9435]), PINS[n])


ARMS = (
    "insidePair",
    "blockPair",
    "productPair",
    "duplicate",
    "distance",
    "swapZ",
    "off",
    "inside",
    "avgX",
    "avgZ",
    "neutral",
)


def report():
    from rtm_repair_memodayjointread_fablab import ROWS as fablab
    from rtm_repair_memodayjointread_observatory import ROWS as observatory

    rows = np.asarray(observatory + fablab)
    if (
        rows.shape != (16, 2, 6)
        or len(set(rows.flat)) != 192
        or len(observatory) != 8
        or not all(t.strip() for t in rows.flat)
    ):
        raise ValueError("Expected two unique bilingual domains")
    focus = pair.focus
    for prior in (
        focus.read(9267),
        pair.transfer.fresh.read(9316),
        pair.transfer.read(9323),
        pair.read(9365),
        previous.read(9386),
    ):
        if any(
            set(v.flat).intersection(rows.flat)
            for k, v in prior.items()
            if k.endswith(("questions", "reports"))
        ):
            raise ValueError("Reused test or training text")
    questions, reports = focus.flatten(rows)
    return {
        "run": 9435,
        "registration": REG,
        "sources": [PINS[n] for n in (9267, 9316, 9323, 9365, 9386)],
        "seeds": [943501, 943502],
        "layout": "Eight observatory and eight fabrication workshop contexts. New report graph and hook-only history.",
    }, focus.experience(943502) | {
        "questions": questions,
        "reports": reports,
        "index": focus.edges(943501),
    }


if __name__ == "__main__":
    io.save(file(9435, "data"), *report())
