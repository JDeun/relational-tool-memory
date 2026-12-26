"""R9239. Compare an isolated internal value path to two prespecified direct readers."""

import numpy as np
import rtm_repair_memodayonly_data as d
from rtm_repair_memodaygate_policy import combine as all_scores
from rtm_repair_memodayreflect_linear import predict


def combine(bank, heads, raw):
    computed = all_scores(bank, heads, raw)
    signs = computed["direction"]
    y = computed["scores"]
    only = y[:, 7]
    off = np.broadcast_to(predict(raw["z17"], heads, "alone"), only.shape)
    scores = np.stack(
        [
            only,
            off,
            only[:, ::-1],
            y[:, 4],
            y[:, 5],
            y[:, 0],
            y[:, 6],
            y[:, 8],
            y[:, 9],
        ],
        axis=1,
    )
    return {"direction": signs, "scores": scores, "pred": (scores > 0).astype(np.int8)}


def report():
    return {
        "run": 9239,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9225, 9237, 9238)],
        "arms": d.ARMS,
        "layout": "Strictly frozen R9225 heads. Only the internal hidden state enters the primary reader. Off uses original hidden state and reverse uses the other institution.",
    }, combine(d.read(9237), d.gate.read(9225), d.read(9238))


if __name__ == "__main__":
    d.io.save(d.file(9239, "policy"), *report())
