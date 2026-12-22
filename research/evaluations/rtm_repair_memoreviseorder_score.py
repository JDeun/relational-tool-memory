"""R7865. Reorder the same pair using only historical audits."""

import numpy as np
import rtm_repair_memoreviseorder_policy as p
from rtm_repair_memoretrust_score import adjusted
from rtm_repair_memorevise_score import regime

io, PINS, src = p.io, p.PINS, p.src
LOCK = "cd15f174e293699f58e73fda8ce3fd337e0fccc4ad10724ab84f7c5d1d2e0e06"
COMMIT = "541f04dff534629eda05eef0a7f3265f0a69265f"
DEST = p.file(7865, "score")
OTHER = [2, 3, 4, 6, 7, 12, 13, 14]


def evaluate(z, x):
    v = z["vote"]
    if v.shape != (2, 64, 2, 2, 2, 15) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Bad votes")
    q = x["reverse"]
    if q.shape != (5, 8) or not ((q >= 0) & (q <= 1)).all():
        raise ValueError("Bad policy")
    np.testing.assert_array_equal(x["rates"], p.RATES)
    flipped = v[:, :, ::-1].swapaxes(3, 4)

    def scores(v):
        return np.stack([regime(v, *r) for r in p.RATES], 2)

    original, other = scores(v), scores(flipped)
    np.testing.assert_allclose(
        other, original[:, :, [1, 0, 3, 2, 4]], rtol=0, atol=1e-12
    )
    g = original[..., None] + (other - original)[..., None] * q[:, None, :]
    avg = g.mean(2)
    delta = g[:, :, :, 0, 0] - g[:, :, :, 0, 1]
    tests = np.stack(
        [delta.mean(2), avg[:, :, 0, 0] - avg[:, :, 0, 3], delta[:, :, [1, 3]].mean(2)],
        -1,
    )
    controls = avg[:, :, :1, 0] - avg[:, :, OTHER, 0]
    a, b = adjusted(tests), adjusted(controls)
    keep = (
        (tests.mean(1) >= [0.01, 0.01, 0.02]).all(1)
        & (a <= 0.05).all(1)
        & (delta.mean(1)[:, [0, 2, 4]] >= -0.01).all(1)
    )
    superior = (controls.mean(1) >= 0.02).all(1) & (b <= 0.05).all(1)
    return {
        "groups": g,
        "summary": avg.mean(1),
        "gain": tests.mean(1),
        "impact": delta.mean(1),
        "lead": controls.mean(1),
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "superior": superior,
    }


def report():
    if LOCK != PINS[7864]:
        raise ValueError("Switch changed")
    return {
        "run": 7865,
        "registration": p.REG,
        "sources": [PINS[7861], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, error regime, readout, placement. Gain against time, random and time restricted to higher earlier reliability.",
    }, evaluate(io.load(src.file(7861, "policy"), PINS[7861]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
