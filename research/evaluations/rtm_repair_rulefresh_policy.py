"""R7357. Freeze the held-out replication, partial evidence, and their direct controls."""

import numpy as np
import rtm_repair_rulefresh_data as src
import rtm_repair_ruleonce_policy as once
import rtm_repair_ruleprobe_policy as prior

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7357, "policy")
SOURCES = (7351, 7354, 7355, 7356)


def plans(d):
    old = once.trust.plans(*once.trust.observations(d))
    ceiling = once.restrict(old)
    frozen = io.load(once.DEST, PINS[7351])
    for k in ("gain", "threshold"):
        np.testing.assert_allclose(ceiling[k], frozen[k], atol=1e-12, rtol=0)
    return {**old, "original": old["state"], **ceiling}


def bank(d, x):
    margins = prior.gain.base.margin(x["logits"])
    if margins.shape != (31, 128):
        raise ValueError("Incomplete stage layout")
    methods = []
    for start, scores in ((17, d["score"][0]), (9, d["soft"])):
        direct = once.direct({**d, "score": scores[None]}, x)
        outputs = []
        for reused in (13, 25):
            inside = np.stack(
                [
                    np.broadcast_to(margins[0], (4, 128)),
                    *(margins[i : i + 4] for i in (1, 5, start, 21, reused)),
                ],
                -1,
            )
            outputs.append(
                np.concatenate(
                    (prior.gain.base.vote(inside).astype(np.int8), direct), -1
                )
            )
        methods.append(np.stack(outputs, 1))
    return np.stack(methods)


def inputs():
    data = io.load(src.DEST, PINS[7354])
    raws = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7355)]
    return data, raws


def report():
    d, x = inputs()
    checks = np.stack([prior.checks(d, row) for row in x])
    return {
        "run": 7357,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Original thresholds, counts and states plus raw [exact/partial, model, history, swapped probe, request, method]. Methods off, relation, fusion, one-use, rotated, reuse, 245 matched direct controls.",
    }, {
        **plans(d),
        "raw": np.stack([bank(d, r) for r in x], 1),
        "checks": checks,
        "passed": (checks[:, :4] <= 0.002).all(1) & (checks[:, 4:] == 0).all(1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
