"""R9251. Fresh bilingual panels for an amplified value contrast."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayonly_data as prev
from rtm_prefix_locks import PINS

REG = "b693e01fa230306b5d8d69c6185d83f4587731b9"
NAMES = ("data", "qwen", "policy", "score", "verify")
ARMS = (
    "contrast",
    "off",
    "reverse",
    "concat",
    "post",
    "alone",
    "concat3",
    "post3",
    "center",
    "external",
)


def file(n, label):
    if n not in range(9251, 9256) or label != NAMES[n - 9251]:
        raise ValueError("Invalid contrast stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycenterwrite-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9251]), PINS[n])


def pairing():
    y = np.tile([1, 0, 1, 0], (64, 1))
    order = prev.gate.old.prev.pair(y, 925101)
    return order, y[np.arange(64)[:, None, None], order]


def report():
    from rtm_repair_memodaycenterwrite_botany import ROWS as botany
    from rtm_repair_memodaycenterwrite_pottery import ROWS as pottery

    rows = np.asarray(pottery + botany)
    if (
        rows.shape != (32, 2, 5)
        or np.unique(rows).size != 320
        or np.any(np.char.strip(rows) == "")
    ):
        raise ValueError("Expected 320 fresh questions and reports")
    previous = (
        prev.gate.old.prev.read(9192),
        prev.gate.old.read(9206),
        prev.gate.read(9223),
        prev.read(9237),
    )
    if any(
        set(rows.flat) & set(v.flat)
        for panel in previous
        for v in panel.values()
        if v.dtype.kind == "U"
    ):
        raise ValueError("Text reuse in held-out replication")
    rows = rows.reshape(64, 5)
    order, _ = pairing()
    return {
        "run": 9251,
        "registration": REG,
        "sources": [PINS[k] for k in (9192, 9206, 9223, 9237)],
        "seeds": [925101, 925102],
        "layout": "Pottery workshop and botanical garden. Fresh paired institution choices with balanced positive and negative report roles.",
    }, prev.gate.experience(925102) | {
        "questions": rows[:, 0],
        "reports": rows[np.arange(64)[:, None, None], 1 + order],
    }


if __name__ == "__main__":
    io.save(file(9251, "data"), *report())
