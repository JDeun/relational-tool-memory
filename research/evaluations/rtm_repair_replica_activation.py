"""R6597. Gate activation rates, pair errors and opportunity cost on active histories."""

import numpy as np
import rtm_repair_replica_score as score

policy = score.policy
PINS = score.PINS
io = score.io
DEST = score.data.file(6597, "activation")
SPLITS = ("priority", "paraphrase", "literal", "ordinary")


def rates(use):
    if use.shape[-1] != 168 or use.dtype.kind != "b":
        raise ValueError("Expected 168 binary actions")
    return np.stack([a.mean(-1) for a in np.split(use, [48, 96, 144], axis=-1)], -1)


def report():
    y = io.load(score.DEST, PINS[6596])
    use = io.load(policy.gate.DEST, PINS[6594])["active"]
    r = rates(use)
    passing = np.concatenate([r[..., :2] >= 0.9, r[..., 2:] <= 0.05], -1)
    value = y["auto"].mean(-1)
    delta = value - value[:, :, 4:5]
    cost = delta[:, :, :, score.CORE] >= -0.001 - 1e-12
    paired = use[:, :, :48] & ~use[:, :, 96:144]
    return {
        "run": 6597,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6594, 6596)],
        "gates": policy.gate.NAMES,
        "splits": SPLITS,
        "layout": "Rates and threshold results by model, gate and split. Paired requires priority enabled and same ticket literal disabled. Delta by model, seed, gate, scenario and population vs always on. Cost passes for each core scenario and group within 0.001.",
    }, {"rate": r, "classPass": passing, "paired": paired, "delta": delta, "cost": cost}


if __name__ == "__main__":
    io.save(DEST, *report())
