"""R9658. Secondary replication using two familiar subjects with unseen text."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaypartial_data as prev
from rtm_prefix_locks import PINS

REG = "57bf63024bdcf1e423afc15629905f17eefe1d89"
NAMES = (
    "data",
    "policy",
    "qwen",
    "gemma",
    "seal",
    "score",
    "verify",
    "cost",
    "check",
    "compare",
)
ARMS = (
    "adaptive",
    "learnedX",
    "learnedZ",
    "plainX",
    "plainZ",
    "post",
    "off",
    "unit",
    "double",
    "independent",
    "original",
    "reverse",
)
TIMED = tuple(range(7))


def file(n, label):
    if n not in range(9658, 9668) or label != NAMES[n - 9658]:
        raise ValueError("Unknown evidence strength stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytrustscale-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9658]), PINS[n])


def meta(n, sources, layout, **extra):
    return dict(
        run=n,
        registration=REG,
        sources=[PINS[k] for k in sources],
        layout=layout,
        **extra,
    )


def report():
    from rtm_repair_memodaypartial_ferry import ROWS as ferry
    from rtm_repair_memodaypartial_pottery import ROWS as pottery

    full = prev.prev
    rows = np.asarray(ferry + pottery)
    if rows.shape != (16, 2, 6) or len(set(rows.flat)) != rows.size:
        raise ValueError("Expected distinct strings")
    questions, reports = full.focus.flatten(rows)
    history = [(s, n) for s, n, _ in full.TRAIN] + [
        (full.focus, 9267),
        (full, 9617),
        (prev, 9648),
    ]
    for mod, n in history:
        for key, v in mod.read(n).items():
            if key.endswith(("questions", "reports")) and set(rows.flat) & set(v.flat):
                raise ValueError("Repeated language")
    return meta(
        9658,
        [n for _, n in history],
        "Ferries and pottery. New sentences in familiar domains. Use the same histories as R9648, without pooling.",
        seed=965801,
    ), {"questions": questions, "reports": reports, "index": full.focus.edges(965801)}


if __name__ == "__main__":
    io.save(file(9658, "data"), *report())
