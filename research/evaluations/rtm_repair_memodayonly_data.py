"""R9237. Two new bilingual domains for the fixed no-bypass candidate."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaygate_data as gate
from rtm_prefix_locks import PINS

REG = "e87252e86ab0e747028701901dc0ad1289030c4e"
NAMES = ("data", "qwen", "policy", "score", "verify")
ARMS = ("alone", "off", "reverse", "concat", "post", "gate", "swap", "add", "pooled")


def file(n, label):
    if n not in range(9237, 9242) or label != NAMES[n - 9237]:
        raise ValueError("Invalid gate-only replication stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayonly-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9237]), PINS[n])


def pairing():
    y = np.tile([1, 0, 1, 0], (64, 1))
    order = gate.old.prev.pair(y, 923701)
    return order, y[np.arange(64)[:, None, None], order]


def report():
    from rtm_repair_memodayonly_games import ROWS as games
    from rtm_repair_memodayonly_press import ROWS as press

    rows = np.asarray(press + games)
    if (
        rows.shape != (32, 2, 5)
        or np.unique(rows).size != 320
        or np.any(np.char.strip(rows) == "")
    ):
        raise ValueError("Expected 320 fresh questions and reports")
    previous = gate.old.prev.read(9192), gate.old.read(9206), gate.read(9223)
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
        "run": 9237,
        "registration": REG,
        "sources": [PINS[k] for k in (9192, 9206, 9223)],
        "seeds": [923701, 923702],
        "layout": "Community press and board game cafe. Fresh paired institution choices with balanced positive and negative report roles.",
    }, gate.experience(923702) | {
        "questions": rows[:, 0],
        "reports": rows[np.arange(64)[:, None, None], 1 + order],
    }


if __name__ == "__main__":
    io.save(file(9237, "data"), *report())
