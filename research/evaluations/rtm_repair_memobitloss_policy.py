"""R8212. Direct posterior decision rules for a whole profile or one state."""

import numpy as np
import rtm_repair_memoagreecheck_data as data
import rtm_repair_memogapcheck_policy as p
from rtm_repair_memobitloss_read import read

io, PINS = p.io, p.PINS
REG = "65c0ae069b396ad177b401caf7d5123a07ab7aa9"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memobitloss-{label}.json"


DEST = file(8212, "policy")


def build(d, h, fixed, models):
    prob = np.stack([p.old.filter_source(a)[0].repeat(8) for a in h["audit"]])
    decisions = np.stack(
        [
            np.stack(
                [
                    read(
                        x["emb"],
                        d["bits"],
                        d["train"],
                        fixed["choice"][i],
                        float(h["beta"][i]),
                        h["order"][s],
                        prob[s],
                    )
                    for i, x in enumerate(models)
                ]
            )
            for s in (0, 1)
        ]
    )
    if decisions.shape != (2, 2, 8192, 2, 8, 2) or decisions.dtype.kind != "b":
        raise ValueError("Expected two decisions per response")
    return {"prob": prob, "decisions": decisions}


def report():
    d = io.load(data.DEST, PINS[8203])
    h = io.load(p.DEST, PINS[8209])
    fixed = io.load(data.file(8206, "policy"), PINS[8206])
    models = [
        io.load(data.file(8204 + i, name), PINS[8204 + i])
        for i, name in enumerate(data.MODELS)
    ]
    return {
        "run": 8212,
        "registration": REG,
        "sources": [PINS[i] for i in (8203, 8204, 8205, 8206, 8209)],
        "layout": "Environment, model, case, report, original state order, MAP and marginal decisions. No labels from held-out requests.",
    }, build(d, h, fixed, models)


if __name__ == "__main__":
    io.save(DEST, *report())
