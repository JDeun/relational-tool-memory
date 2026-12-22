"""R8224. Four training losses crossed with five initializations and two frozen representations."""

import numpy as np
import rtm_repair_memosplit_data as p
from rtm_repair_memotutor_features import inputs
from rtm_repair_memotutor_train import apply, fit

REG = "35589cb71bc0e56ecac69539a08aadfbbccc0418"
io, PINS = p.io, p.PINS
ARMS = ("plain", "selector", "value", "both")
SEEDS = tuple(range(822401, 822406))


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotutor-{label}.json"


DEST = file(8224, "policy")


def prepare(d, capture):
    x = inputs(d, {k: capture[k] for k in ("peak", "probe", "choice", "reply")})
    params, trace = fit(x, d["train"], d["steps"], SEEDS)
    logits, pick = apply(x, params)
    return {
        "label": x["label"],
        "params": params,
        "trace": trace,
        "logits": logits,
        "pick": pick,
    }


def report():
    d = io.load(p.DEST, PINS[8215])
    rows = [
        prepare(d, io.load(p.file(n, name), PINS[n]))
        for n, name in enumerate(p.MODELS, 8216)
    ]
    return {
        "run": 8224,
        "registration": REG,
        "sources": [PINS[n] for n in range(8215, 8218)],
        "arms": ARMS,
        "seeds": SEEDS,
        "layout": "Model, initialization, auxiliary supervision, wording, alternative (skip, no, yes), state. No test answers.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
