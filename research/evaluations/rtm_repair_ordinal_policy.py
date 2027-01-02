"""R6608. Apply frozen ridge gates to shuffled, unseen instruction permutations."""

import numpy as np
import rtm_repair_ordinal_data as data
import rtm_repair_replica_gate as gate

io = data.io
PINS = data.PINS
MODELS = gate.trust.MODELS
DEST = data.file(6608, "policy")


def predict(x, text, w, name):
    matrices = [
        x["prefix_middle"],
        x["prefix_mlpInput"],
        gate.ngrams(text)[gate.TRAIN :],
        gate.size(text)[gate.TRAIN :],
    ]
    scores = []
    for k, values in zip(gate.NAMES[:4], matrices, strict=True):
        key = name + "_" + k
        design = gate.probe.unit(values - w[key + "_mean"])
        scores.append(gate.probe.predict(design, w[key + "_coef"]))
    ans = np.stack([*scores, np.ones_like(scores[0]), -np.ones_like(scores[0])])
    if ans.shape != (6, 96) or not np.isfinite(ans).all():
        raise ValueError("Gate output")
    return ans


def report():
    old = io.load(data.prev.DEST, PINS[6587])
    z = io.load(data.DEST, PINS[6605])
    fit = io.load(gate.DEST, PINS[6594])
    text = np.concatenate([old["prefix"][: gate.TRAIN], z["prefix"]])
    scores = []
    for j, name in enumerate(MODELS):
        u = io.load(data.file(6606 + j, name), PINS[6606 + j])
        scores.append(predict(u, text, fit, name))
    scores = np.stack(scores)
    return {
        "run": 6608,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6587, 6594, 6605, 6606, 6607)],
        "models": MODELS,
        "gates": gate.NAMES,
        "layout": "Score and activation by model, frozen classifier and shuffled rendering. Predict sees no key, ticket order or held group. Character vocabulary and length scaling use only the same 120 original training strings.",
    }, {"score": scores, "active": scores >= 0}


if __name__ == "__main__":
    io.save(DEST, *report())
