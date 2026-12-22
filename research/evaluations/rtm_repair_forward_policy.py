"""R7372. Frozen predictions given one past state and one observed response."""

import numpy as np
import rtm_repair_forward_data as src
import rtm_repair_ruleprobe_policy as prior

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7372, "policy")
SOURCES = (7369, 7370, 7371)


def bank(d, x):
    if x["logits"].shape != (31, 128, 2, 2):
        raise ValueError("Incomplete forward traces")
    baseline = prior.bank(d, x)
    # A matching program has mass 4 after observation, all others keep 1.
    # Removing uninspected mass leaves 3 only for matches, without any receipt weights.
    hits = (d["mass"][[3, 6]] - d["mass"][0]).sum(2)
    if (hits < 0).any() or (hits % 3).any():
        raise ValueError("Invalid inspected mass")
    strict = np.sign(hits[..., 0] - hits[..., 1]).astype(np.int8)
    extra = np.broadcast_to(strict, baseline.shape[:-1])
    return np.concatenate((baseline, extra[..., None]), axis=-1)


def inputs():
    data = io.load(src.DEST, PINS[7369])
    raws = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7370)]
    return data, raws


def report():
    d, x = inputs()
    checks = np.stack([prior.checks(d, row) for row in x])
    return {
        "run": 7372,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "pairs": prior.gain.PAIRS,
        "layout": "Raw by model, signs relative to world zero, response source, ticket, method. Off, relation, fusion, uninspected, random, active, original 245 matched direct comparisons and one direct strict inspection ignoring historical signs. Both worlds share prompts and all unchecked signs.",
    }, {
        "raw": np.stack([bank(d, r) for r in x]),
        "checks": checks,
        "passed": (checks[:, :4] <= 1e-5).all(1) & (checks[:, 4:] == 0).all(1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
