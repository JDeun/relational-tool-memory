"""R9316. Freeze an unrelated bilingual report panel and fresh source relations."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayfocusgem_train as gem
import rtm_repair_memodayfocuspair_data as focus
from rtm_prefix_locks import PINS

REG = "8426c3be21e6bcb934c1ec6c023456c88262cc1c"
NAMES = ("data", "fit", "qwen", "gemma", "policy", "score", "verify")
MODELS = ("q", "g")
ARMS = (*focus.ARMS, "selfGate")


def file(n, label):
    if n not in range(9316, 9323) or label != NAMES[n - 9316]:
        raise ValueError("Unknown fresh two-question stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfreshpair-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9316]), PINS[n])


def old(which):
    if which == "q":
        return focus.read(9269)
    if which == "g":
        return gem.read(9311)
    raise ValueError("Invalid backbone")


def training(which):
    if which == "q":
        return focus.read(9268)
    if which == "g":
        return gem.read(9310)
    raise ValueError("Invalid backbone")


def unpack(heads, model):
    return {key[2:]: x for key, x in heads.items() if key.startswith(model + "_")}


def report():
    from rtm_repair_memodayfreshpair_planetarium import ROWS as sky
    from rtm_repair_memodayfreshpair_workshop import ROWS as makers

    bank = focus.read(9267)
    rows = np.asarray(sky + makers)
    if (
        len(sky) != 8
        or len(makers) != 8
        or any(
            set(rows.flat).intersection(bank[key].flat)
            for key in ("questions", "reports", "train_questions", "train_reports")
        )
    ):
        raise ValueError("Repeated text or split mismatch")
    questions, reports = focus.flatten(rows)
    return {
        "run": 9316,
        "registration": REG,
        "sources": [PINS[9267]],
        "seeds": [931601, 931602],
        "layout": "New planetarium and workshop questions and four report versions. Independent edge orders and new paired institution joins.",
    }, focus.experience(931602) | {
        "questions": questions,
        "reports": reports,
        "index": focus.edges(931601),
    }


if __name__ == "__main__":
    io.save(file(9316, "data"), *report())
