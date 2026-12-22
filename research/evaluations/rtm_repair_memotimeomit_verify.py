"""R8325. Recreate every decision with packed lookup tables and recompute intervals."""

import numpy as np
import rtm_repair_memotimeomit_policy as p
from rtm_repair_memotimeomit_audit import audit
from rtm_repair_memotimeomit_check import check

io, PINS = p.io, p.PINS
DEST = p.file(8325, "verify")


def report():
    earlier = io.load(p.p.DEST, PINS[8272])
    base = io.load(p.p.file(8276, "score"), PINS[8276])
    locked = io.load(p.DEST, PINS[8323])
    z = io.load(p.file(8324, "score"), PINS[8324])
    eq = np.testing.assert_array_equal
    rows = []
    for j, name in enumerate(p.p.MODELS):
        raw = io.load(p.p.file(8273 + j, name), PINS[8273 + j])
        sim, states = raw["sim"], raw["states"]
        history = np.repeat(earlier["archiveTruth"][None], 128, axis=0).astype(int)
        i = np.arange(128)
        nearest = sim.argmax(1)
        bits = np.unpackbits(
            np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little"
        )
        for m, mask in enumerate(bits):
            copy = history.copy()
            copy[i, nearest] = copy[i, nearest] != mask
            rerun = audit(sim, copy, states)
            for key, values in rerun.items():
                eq(values, locked[key][j, m])
            row = states == rerun["choice"][:, None]
            eq(~row, z["keep"][j, m])
            eq(base["target"][row], z["reply"][j, m])
        rows.append(
            check(
                locked["actions"][j],
                z["reply"][j],
                z["keep"][j],
                base["target"],
                base["group"],
                {k: a[j] for k, a in z.items()},
            )
        )
    return {
        "run": 8325,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8272, 8273, 8274, 8276, 8323, 8324)],
        "layout": "Reconstruct all 256 masks on each model, compare all branches, verify the one observed reply and resample paired counts.",
    }, p.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
