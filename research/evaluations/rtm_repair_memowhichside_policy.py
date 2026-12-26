"""R7783. Select an observation using only the pre-check margins and previous votes."""

import numpy as np
import rtm_repair_memoeditmap_data as base
import rtm_repair_memofixedref_data as prev
from rtm_repair_memodepend_policy import execute

io, PINS = base.io, base.PINS
REG = "b5e8b45808168fa32ce87b09dbad2c5afac18a11"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memowhichside-{label}.json"


DEST = file(7783, "policy")
READ = np.array([0, 1, 2, 4, 6])
ALT = np.array([1, 0, 3, 5, 3])


def rank(m, v):
    if m.shape != v.shape or m.shape[-2:] != (2, 8) or not np.isfinite(m).all():
        raise ValueError("Invalid scores")
    np.testing.assert_array_equal(v, np.where(abs(m) <= 1e-12, 0, np.sign(m)))
    a = np.abs(m[..., READ])
    high = np.sign(a[..., 0, :] - a[..., 1, :])
    conflict = (v[..., READ] != v[..., ALT]).astype(np.int8)
    choice = conflict[..., 0, :] - conflict[..., 1, :]
    return np.stack([np.zeros_like(high), high, -high, choice], -1).astype(np.int8)


def policy(d, checked, runs):
    np.testing.assert_array_equal(checked, runs[:, :, 0])
    if (checked[:, :, 1] == checked[:, :, 2]).any():
        raise ValueError("Ambiguous observation")
    if d["vote"].shape != (2, 4, 1024, 2, 8):
        raise ValueError("Wrong dimensions")
    return {"order": rank(d["margins"], d["vote"]), "checked": checked}


def report():
    d = io.load(prev.file(7780, "policy"), PINS[7780])
    raw = io.load(base.DEST, PINS[7771])
    return {
        "run": 7783,
        "registration": REG,
        "sources": [PINS[7771], PINS[7780]],
        "layout": "Side choice for a single verification, held fixed over possible changes. Backbone, past world, display, reader (new, old, sum, mimic, ridge), policy (random, high, low, disagreement). Left 1, right -1, uniform 0. Rerun outputs for audit only.",
    }, policy(d, execute(base.factories()), raw["runs"])


if __name__ == "__main__":
    io.save(DEST, *report())
