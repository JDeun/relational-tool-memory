"""R9547. What can a common binary selector change about the excess hits?"""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayearlygate_data as e
import rtm_repair_memodaytailpair_data as pair
import rtm_repair_memodaywordshift_data as w
from rtm_prefix_locks import PINS
from rtm_repair_memodaymixfit_fit import blend, heads
from rtm_repair_memodayreflect_linear import predict

REG = "dc6691108485e172a8445dac982b915df260a094"
NAMES = ("paths", "score", "verify")


def file(n, label):
    if n not in range(9547, 9550) or label != NAMES[n - 9547]:
        raise ValueError("Unknown binary comparison")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaybinarycap-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9547]), PINS[n])


def responses(raw, head):
    fallback = predict(blend(raw["x"])[4], head, "avgX")
    base = np.stack([predict(side, head, "avgZ") for side in raw["z"]]).mean(0)
    inside, direct = [
        np.stack([predict(a, head, "avgZ") for a in states])
        for states in (raw["shifted"][0], blend(raw["z"]))
    ]
    diffs = np.stack([inside - base, direct - direct[4]])
    if not np.isfinite(diffs).all() or not np.isfinite(fallback).all():
        raise ValueError("Non-finite prediction")
    mask = (diffs != 0) & (np.arange(9)[:, None, None] != 4)
    return (np.where(mask, diffs, fallback) > 0).reshape(2, 9, 16, 16)


def report():
    model = pair.read(9486)
    opened = np.stack(
        [
            [responses(source.read(n + i), heads(model, i)) for i in range(2)]
            for source, n in ((e, 9521), (w, 9542))
        ]
    )
    return {
        "run": 9547,
        "registration": REG,
        "sources": [PINS[n] for n in (9486, 9521, 9522, 9542, 9543)],
        "layout": "All-open predictions by panel, model, shifted z / direct z, posterior tick, context and item. Both use midpoint x on closure. No histories or labels.",
    }, {"opened": opened}


if __name__ == "__main__":
    io.save(file(9547, "paths"), *report())
