"""R7717. Compare five direct readouts to the previously seen relation-only outputs."""

import numpy as np
import rtm_repair_memochannel_policy as p
from rtm_repair_memodisplay_score import target

io, PINS = p.io, p.PINS
LOCK = "1c66d69ad400ceea6fafa06c4b3f63ad401d7440f557745bd0d14cdd1dc78fc3"
COMMIT = "35fc26ac32453168ab77a3e5f2bfc10bbbcc2871"
DEST = p.file(7717, "score")


def evaluate(z, x):
    v = z["vote"]
    if v.shape != (2, 4, 1024, 5) or x["vote"].shape != (2, 4, 1024, 20):
        raise ValueError("Missing readouts")
    ref = x["vote"][..., 15, None]
    if not np.isin(ref, (-1, 0, 1)).all() or not np.isin(v, (-1, 0, 1)).all():
        raise ValueError("Unknown vote code")
    agreement = (v == ref).mean((1, 2))
    points = (1 + np.concatenate([v, ref], -1) * target()[None, :, :, None]) / 2
    by = points.reshape(2, 4, 16, 4, 2, 8, 6)
    groups = by.mean((1, 3, 4, 5))
    overall = groups.mean(1)
    language = by.mean((1, 2, 3, 5))
    diff = points[..., :5] - points[..., 5:]
    change = diff.mean((1, 2))
    repair = np.maximum(diff, 0).mean((1, 2))
    damage = np.maximum(-diff, 0).mean((1, 2))
    np.testing.assert_array_equal(change, repair - damage)
    keep = ((agreement >= 0.99) & (abs(change) <= 0.01)).all(0)
    return {
        "overall": overall[:, :5],
        "groups": groups[..., :5],
        "language": language[..., :5],
        "baseline": overall[:, 5],
        "agreement": agreement,
        "repair": repair,
        "damage": damage,
        "delta": change,
        "keep": keep,
    }


def report():
    if LOCK != PINS[7716]:
        raise ValueError("Altered policy")
    return {
        "run": 7717,
        "registration": p.REG,
        "sources": [LOCK, PINS[7707]],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Exploratory reuse of the R7704 panel. Accuracy change relative to R7707 relation only. Agreement includes identical ties. Keep requires both models.",
    }, evaluate(io.load(p.DEST, LOCK), io.load(p.src.file(7707, "policy"), PINS[7707]))


if __name__ == "__main__":
    io.save(DEST, *report())
