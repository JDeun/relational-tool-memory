"""R6488. Independently replay write choices and enforce all transfer gates."""

import numpy as np
import rtm_repair_intent_audit as audit
import rtm_repair_intent_outcome as v
import rtm_repair_intent_threshold as th
from test_repair_intent_reference import reference

io = v.io
PINS = v.PINS
DEST = v.p.data.file(6488, "verify")


def verdict(k, w):
    # Retain all methods for diagnosis but never select the gate after scoring.
    g = len(v.p.GATES)
    intent = k["pass"]
    value = w["useful"][:, :g].all((-1, -2))
    unique = w["unique"][:, :g].all((-1, -2))
    return np.stack(
        [intent, value, unique, intent & value, intent & value & unique], -1
    )


def report():
    k, u, sign, c = v.inputs()
    w = io.load(v.DEST, PINS[6485])
    b = io.load(th.DEST, PINS[6486])
    check = io.load(audit.DEST, PINS[6487])
    np.testing.assert_allclose(
        b["delta"],
        w["values"][:, th.HIGH, :, 0] - w["values"][:, 0, :, 0],
        atol=1e-12,
        rtol=0,
    )
    if not check["paired"].all():
        raise ArithmeticError("Display order mismatch")
    methods = [0, th.HIGH]
    error = np.empty((2, 2, 2, sign.shape[2], 2, 4))
    for j in range(len(k["gate"])):
        for i, method in enumerate(methods):
            for seed, x in enumerate(sign[j]):
                for h, head in enumerate(x):
                    result = reference(
                        head, k["off"][j], k["gate"][j, method], u["topic"], c
                    )
                    error[j, i, seed, h] = abs(result - w["values"][j, method, seed, h])
    np.testing.assert_allclose(error, 0, atol=1e-12, rtol=0)
    decisions = verdict(k, w)
    return {
        "run": 6488,
        "registration": v.p.data.REG,
        "freeze": v.score.FREEZE,
        "sources": [
            PINS[n] for n in (6441, 6462, 6466, 6469, 6470, 6484, 6485, 6486, 6487)
        ],
        "verified": [v.GATES[i] for i in methods],
        "layout": "Errors by model, verified gate, seed, reader, population, metric. Checks by model and gate: intent, useful, unique, intent and useful, all three. Accept requires both models. Primary joint, conservative diagnostic.",
    }, {"error": error, "checks": decisions, "accept": decisions.all(0)}


if __name__ == "__main__":
    io.save(DEST, *report())
