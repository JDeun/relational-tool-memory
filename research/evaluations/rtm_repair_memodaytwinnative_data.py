"""R9457. New bilingual reports for frozen, paired full-depth inference."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayfocuspair_data as focus
from rtm_prefix_locks import PINS

REG = "76cfb2879e169ff588c124e12b57ab1c0de924e2"
NAMES = ["data", "qwen", "gemma", "policy", "score", "verify"]


def file(n, label):
    if n not in range(9457, 9463) or label != NAMES[n - 9457]:
        raise ValueError("Unexpected stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytwinnative-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9457]), PINS[n])


ARMS = (
    "shift",
    "post",
    "off",
    "logit",
    "probability",
    "hard",
    "avgX",
    "avgZ",
    "reverse",
    "old",
)


def report():
    import rtm_repair_memodayjointread_data as last
    from rtm_repair_memodaytwinnative_marina import ROWS as marina
    from rtm_repair_memodaytwinnative_pottery import ROWS as pottery

    rows = np.asarray(pottery + marina)
    questions, reports = focus.flatten(rows)
    for bank in (
        focus.read(9267),
        last.pair.transfer.fresh.read(9316),
        last.pair.transfer.read(9323),
        last.pair.read(9365),
        last.previous.read(9386),
        last.read(9435),
    ):
        if any(
            set(rows.flat) & set(val.flat)
            for k, val in bank.items()
            if k.endswith(("questions", "reports"))
        ):
            raise ValueError("Duplicate text across panels")
    return {
        "run": 9457,
        "registration": REG,
        "sources": [PINS[i] for i in (9267, 9316, 9323, 9365, 9386, 9435)],
        "seed": 945701,
        "layout": "Eight pottery and eight marina contexts, each with two questions, two languages and four reports. No history or reliability labels.",
    }, {"questions": questions, "reports": reports, "index": focus.edges(945701)}


if __name__ == "__main__":
    io.save(file(9457, "data"), *report())
