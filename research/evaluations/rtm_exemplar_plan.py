"""R5934. Lock all assignments, conditional probabilities and comparison rules."""

import json

import numpy as np
import rtm_exemplar_fit as fit
import rtm_exemplar_risk as risk
import rtm_exemplar_source as source
from rtm_prefix_locks import PINS

io = source.io
REG = source.seal.REG
DEST = source.file(5934, "exemplar-plan")


def read(i, x):
    name = source.data.plan.MODELS[i]
    path = source.file(5932 + i, "exemplar-" + name)
    v = io.load(path, PINS[5932 + i])
    m = json.loads(path.read_text())
    meta = source.data.metadata(i)
    anchor = io.load(source.DEST, PINS[5931])
    if not (
        m["revision"] == meta["revision"]
        and m["name"] == name
        and m["run"] == 5932 + i
        and m["source"] == PINS[5931]
        and m["registration"] == REG
        and m["restored"] == 0
        and m["checkedTools"] == [0, 39]
        and m["ordinary"] == [6, 0]
        and m["forwardRows"] == 10560
        and m["seal"]
        == anchor["values"][i]
        == source.seal.digest({k: x[k] for k in source.seal.INPUTS})
        and tuple(m["arms"]) == fit.ARMS[:5]
        and m["replayError"] <= 0.001
    ):
        raise ValueError("Changed backbone, source or control")
    return v["logits"]


def report():
    assert risk.ARMS == fit.ARMS and risk.RATES == fit.Q
    results = []
    for i in range(2):
        x = source.data.build(i)
        z = fit.features(x, read(i, x))
        y = source.trial.training(x)
        results.append({**fit.predict(z, y), "features": z, "training": y})
    values = {k: np.stack([a[k] for a in results]) for k in results[0]}
    risk._frozen(values)
    np.testing.assert_array_equal(*values["training"])
    return {
        "run": 5934,
        "registration": REG,
        "sources": [PINS[j] for j in (5931, 5932, 5933)],
        "models": source.data.plan.MODELS,
        "arms": fit.ARMS,
        "rates": fit.Q,
        "axes": "prob=model,arm,assumed noise,tool,inspected,reported message index,other in ascending order. p=message 0. score excludes skip. features include 16 training tools first. choice=ridge,softmax multiplier.",
    }, {**values, "hypotheses": fit.HYP, "others": fit.OTHER}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
