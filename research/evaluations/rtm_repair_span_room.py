"""R6639. Optimistic room for a different write under three fixed decisions."""

import numpy as np
import rtm_repair_span_contrast as paired

score = paired.score
io = score.io
PINS = score.PINS
data = score.data
REG = "05a6725fd7b7c74531f1df04090a172fc941aa70"
DEST = data.file(6639, "room")
GATES = ("mean", "paired", "always")


def panel():
    v, ticket, prior = score.inputs()
    both = io.load(paired.intent.paired.DEST, PINS[6633])["active"]
    mask = np.stack([prior[:, 0], both[:, 0], prior[:, 6]], 1)
    edge = io.load(score.old.DEST, PINS[6596])["edge"][list(score.policy.CONDITIONS)]
    return v, ticket, mask, edge


def combine(left, right):
    return np.stack([left[:, :, 0], right[:, :, 0], left[:, :, 6]], 2)


def report():
    raw = io.load(score.DEST, PINS[6628])
    both = io.load(paired.DEST, PINS[6635])
    v, ticket, mask, edge = panel()
    controls = combine(raw["controls"], both["controls"])
    actual = combine(raw["rate"], both["rate"])[:, :, :, 0]
    targets = controls + np.array([0.03, 0.01, 0.01])
    ceiling = np.empty_like(actual)
    for m, s, a in np.ndindex(2, 2, 3):
        ideal = np.where(mask[m, a, ticket], np.sign(edge), v[m, s, 0, 1])
        ceiling[m, s, a] = score.old.measure(ideal, edge).mean(-1)
    if (ceiling + 1e-12 < actual).any():
        raise ArithmeticError("Upper bound violated")
    return {
        "run": 6639,
        "registration": REG,
        "sources": [PINS[n] for n in (6591, 6596, 6622, 6627, 6628, 6633, 6635)],
        "gates": GATES,
        "layout": "Post-hoc ceiling if any active event can be answered with access to clean labels. Disabled answers, activation and competing responses stay fixed. Arrays by model, seed, gate, scenario, population. Targets append off, direct, fixed.",
    }, {
        "actual": actual,
        "controls": controls,
        "targets": targets,
        "ceiling": ceiling,
        "slack": ceiling - targets.max(-1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
