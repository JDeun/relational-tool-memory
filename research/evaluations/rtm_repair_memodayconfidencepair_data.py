"""R9365. Independent bilingual panel for confidence-dependent writes."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaytransferpair_data as transfer
from rtm_prefix_locks import PINS

REG = "0ccb19c40d0d3dca004e2e73b7b191a907f241d6"
NAMES = ["data", "qwen", "gemma", "policy", "score", "verify"]


def file(n, label):
    if n not in range(9365, 9371) or label != NAMES[n - 9365]:
        raise ValueError("Invalid memodayconfidencepair stage")
    return (
        io.ROOT
        / f"rtm-autoresearch-{n}-prefix-repair-memodayconfidencepair-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9365]), PINS[n])


focus = transfer.focus
ARMS = (
    "product",
    "off",
    "shared",
    "direct",
    "post",
    "hz",
    "softX",
    "softZ",
    "softHz",
    "meanProduct",
    "softShared",
    "shiftTrust",
    "concat",
    "postConcat",
)


def report():
    from rtm_repair_memodayconfidencepair_aquarium import ROWS as aquarium
    from rtm_repair_memodayconfidencepair_printshop import ROWS as shop

    rows = np.asarray(aquarium + shop)
    if len(aquarium) != 8 or len(shop) != 8:
        raise ValueError("Two complete domains required")
    for bank in (focus.read(9267), transfer.fresh.read(9316), transfer.read(9323)):
        if any(
            set(rows.flat).intersection(v.flat)
            for k, v in bank.items()
            if k.endswith(("questions", "reports"))
        ):
            raise ValueError("Repeated question or report")
    questions, reports = focus.flatten(rows)
    return {
        "run": 9365,
        "registration": REG,
        "sources": [PINS[k] for k in (9267, 9316, 9323)],
        "seeds": [936501, 936502],
        "layout": "Public aquarium and print shop, two facts and two languages. Two fixed signs for original hook controls only.",
    }, focus.experience(936502) | {
        "questions": questions,
        "reports": reports,
        "index": focus.edges(936501),
    }


if __name__ == "__main__":
    io.save(file(9365, "data"), *report())
