"""R9648. New bilingual solar monitoring and wind farm questions."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaycausewrite_data as prev
from rtm_prefix_locks import PINS
from rtm_repair_memodaycausesplit_data import ARMS, TIMED

REG = "f7b15c96128223c330160077f92acb5e4454d000"
NAMES = (
    "data",
    "measure",
    "policy",
    "qwen",
    "gemma",
    "seal",
    "score",
    "verify",
    "cost",
    "check",
)
RULES = ("bankOnly", "both", "ordinary", "past", "pooled", "joint")
__all__ = ["ARMS", "TIMED"]


def file(n, label):
    if n not in range(9648, 9658) or label != NAMES[n - 9648]:
        raise ValueError("Unknown partial replication step")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypartial-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9648]), PINS[n])


def meta(n, sources, layout, **extra):
    return dict(
        run=n,
        registration=REG,
        sources=[PINS[j] for j in sources],
        layout=layout,
        **extra,
    )


def report():
    from rtm_repair_memodaypartial_solar import ROWS as solar
    from rtm_repair_memodaypartial_wind import ROWS as wind

    rows = np.asarray(solar + wind)
    if rows.shape != (16, 2, 6) or len(set(rows.flat)) != rows.size:
        raise ValueError("Expected 192 distinct strings")
    questions, reports = prev.focus.flatten(rows)
    history = [(s, n) for s, n, _ in prev.TRAIN] + [(prev.focus, 9267), (prev, 9617)]
    for mod, n in history:
        for k, v in mod.read(n).items():
            if k.endswith(("questions", "reports")) and set(rows.flat) & set(v.flat):
                raise ValueError("Repeated question or report")
    return meta(
        9648,
        [n for _, n in history],
        "16 solar and wind contexts, two question types, two languages, four report pairs. Later four per subject use paraphrases.",
        seed=964801,
    ), {"questions": questions, "reports": reports, "index": prev.focus.edges(964801)}


if __name__ == "__main__":
    io.save(file(9648, "data"), *report())
