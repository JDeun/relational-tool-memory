"""R9323. Separately test training with a partner and reading with one."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayfreshpair_data as fresh
from rtm_prefix_locks import PINS

focus = fresh.focus
gem = fresh.gem
REG = "d07c982362f68651f8352876a49123704bd264dd"
NAMES = ("data", "qwen", "gemma", "policy", "score", "verify")
ARMS = (*focus.ARMS, "hz", "zh")


def file(n, label):
    if n not in range(9323, 9329) or label != NAMES[n - 9323]:
        raise ValueError("Invalid crossed transfer stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytransferpair-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9323]), PINS[n])


def report():
    from rtm_repair_memodaytransferpair_archive import ROWS as archive
    from rtm_repair_memodaytransferpair_camp import ROWS as camp

    rows = np.asarray(archive + camp)
    if len(archive) != 8 or len(camp) != 8:
        raise ValueError("Two independent domains required")
    for bank in (focus.read(9267), fresh.read(9316)):
        if any(
            set(rows.flat).intersection(v.flat)
            for k, v in bank.items()
            if k.endswith(("questions", "reports"))
        ):
            raise ValueError("Unexpected text overlap")
    questions, reports = focus.flatten(rows)
    return {
        "run": 9323,
        "registration": REG,
        "sources": [PINS[k] for k in (9267, 9316)],
        "seeds": [932301, 932302],
        "layout": "Held-out civic archive and campground questions, reports, join records and correction states.",
    }, focus.experience(932302) | {
        "questions": questions,
        "reports": reports,
        "index": focus.edges(932301),
    }


if __name__ == "__main__":
    io.save(file(9323, "data"), *report())
