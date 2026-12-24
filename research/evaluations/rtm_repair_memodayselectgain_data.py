"""R9586. Untouched evaluation text and the five historical training panels."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayboost_data as boost
import rtm_repair_memodayearlygate_data as early
import rtm_repair_memodayfocuspair_data as focus
import rtm_repair_memodaytailpair_data as pair
import rtm_repair_memodaywordshift_data as words
import rtm_repair_memodaywriter_data as writer
from rtm_prefix_locks import PINS

REG = "04292da19142ccaac56ba1b3f877350bc00a9747"
NAMES = (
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
    "cost",
    "check",
)
TRAIN = (
    (pair, 9482, 9487),
    (early, 9518, 9521),
    (words, 9540, 9542),
    (writer, 9550, 9555),
    (boost, 9570, 9572),
)
NULL = ("What does the report say?", "보고서의 내용은 무엇인가요?")
ARMS = (
    "select",
    "hard",
    "off",
    "selectX",
    "selectZ",
    "selectAvgX",
    "selectAvgZ",
    "selectPost",
    "reverse",
    "prior",
    "plainGate",
    "cue",
    "double",
    "hardX",
    "hardZ",
    "hardAvgX",
    "hardAvgZ",
    "hardPost",
    "doubleX",
    "doubleZ",
    "doubleAvgX",
    "doubleAvgZ",
    "doublePost",
    "fixedSelect",
    "weak",
    "plainGateZ",
)
TIMED = (
    "select",
    "hard",
    "double",
    "selectX",
    "selectZ",
    "selectAvgX",
    "selectAvgZ",
    "selectPost",
    "cached",
    "cachedZ",
    "plainGate",
    "hardZ",
)


def file(n, label):
    if n not in range(9586, 9598) or label != NAMES[n - 9586]:
        raise ValueError("Unexpected strength selection stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayselectgain-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9586]), PINS[n])


def neutral(bank):
    return {
        "reports": bank["reports"],
        "index": bank["index"],
        "questions": np.tile(NULL, 32),
    }


def report():
    from rtm_repair_memodayselectgain_laundry import ROWS as laundry
    from rtm_repair_memodayselectgain_meeting import ROWS as meeting

    rows = np.asarray(meeting + laundry)
    questions, reports = focus.flatten(rows)
    for source, n in [(module, start) for module, start, _ in TRAIN] + [(focus, 9267)]:
        bank = source.read(n)
        if any(
            set(rows.flat) & set(v.flat)
            for k, v in bank.items()
            if k.endswith(("questions", "reports"))
        ):
            raise ValueError("Repeated question or report")
    return {
        "run": 9586,
        "registration": REG,
        "sources": [PINS[n] for n in (9267, 9482, 9518, 9540, 9550, 9570)],
        "seed": 958601,
        "layout": "Virtual meetings and laundry services. Two questions per language, same reports. Later four contexts in each domain deliberately paraphrased. No history.",
    }, {"questions": questions, "reports": reports, "index": focus.edges(958601)}


if __name__ == "__main__":
    io.save(file(9586, "data"), *report())
