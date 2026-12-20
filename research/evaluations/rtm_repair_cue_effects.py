"""R6133. Paired ablation under own and common inspection positions."""

import numpy as np
import rtm_repair_cue_data as cues
import rtm_repair_group_score as group

PINS = cues.PINS
io = cues.io
DEST = group.plan.file(6133, "cue-effects")


def effects(v, raw, target, mask):
    p = v["prob"]
    if not (v["slope"][:, :2] > 0).all():
        raise ValueError("Invalid calibration")
    all_values = np.stack(
        [
            ((p >= 0.5) == target),
            raw["exact"],
            raw["fixed_exact"],
            -((p - target) ** 2),
        ],
        1,
    ).astype(float)
    change = all_values[:, :, [0, 8]] - all_values[:, :, [1, 9]]
    flags = mask[:, None, None]
    counts = flags.sum(-1)
    total = (change[:, :, :, None] * flags).sum(-1)
    means = np.divide(total, counts, out=np.zeros_like(total), where=counts > 0)
    good = change[:, :3, :, None] > 0
    bad = change[:, :3, :, None] < 0
    numbers = np.stack([(cond & flags).sum((-1, -2)) for cond in (good, bad)], -1)
    return {
        "effect": change,
        "pairMean": means,
        "cases": mask.sum((-1, -2)),
        "valid": mask.any(-1),
        "counts": numbers,
    }


def report():
    v = io.load(group.plan.DEST, PINS[6127])
    old = io.load(group.plan.prior.DEST, PINS[6084])
    if not (old["slope"][:, :2] > 0).all():
        raise ValueError("Flat old slope")
    m = io.load(cues.DEST, PINS[6132])
    raw = io.load(group.actions.DEST, PINS[6128])
    target = io.load(group.DEST, PINS[6129])["target"]
    return {
        "run": 6133,
        "registration": cues.REG,
        "sources": [PINS[n] for n in (6084, 6127, 6128, 6129, 6132)],
        "groups": cues.GROUPS,
        "layout": "Model, outcome (first, own, fixed, negative Brier), single/grouped architecture, group, pair. Counts use the first three outcomes, last axis rescued and harmed.",
    }, effects(v, raw, target, m["mask"])


if __name__ == "__main__":
    io.save(DEST, *report())
