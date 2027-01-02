"""R9667. Link the two blind experiments on the same paired histories."""

import numpy as np
import rtm_repair_memodaytrustscale_data as m
from rtm_repair_memodayprobepriority_verify import intervals
from rtm_repair_memodaytwinnative_score import contrasts

eq = np.testing.assert_array_equal


def compare(new, prior):
    if (
        new.ndim != 5
        or prior.ndim != 5
        or new.shape[:3] != (2, 3, 12)
        or prior.shape[:3] != (2, 3, 29)
        or new.shape[-2:] != prior.shape[-2:]
        or new.shape[-1] != 16
        or not np.isfinite(new).all()
        or not np.isfinite(prior).all()
    ):
        raise ValueError("Need paired responses")
    eq(new[:, :, 10], prior[:, :, 0])
    eq(new[:, :, 6], prior[:, :, 2])
    ctx = np.concatenate((new[:, :, :1], prior[:, :, [14, 0, 3, 4, 15, 16]]), axis=2)
    gain, ci = contrasts(ctx)
    eq(gain, ctx[:, :, :1].sum(-1).mean(-1) - ctx.sum(-1).mean(-1))
    np.testing.assert_allclose(ci, intervals(ctx), atol=1e-10, rtol=0)
    win = (gain[:, 0] >= 8) & (ci[:, 0, :, 0] > 0) & (gain[:, 1:] >= -1).all(1)
    return {"gain": gain, "ci": ci, "vsGraded": win[:, 1], "vsAll": win[:, 1:].all(1)}


def report():
    s, first = map(m.prev.read, (9654, 9655))
    newer, valid, cost = map(m.read, (9663, 9664, 9666))
    out = compare(newer["context"][0], s["context"])
    out["complete"] = (
        out["vsGraded"] & valid["internal"][0] & first["hooks"] & cost["efficient"]
    )
    return m.meta(
        9667,
        [9654, 9655, 9663, 9664, 9666],
        "Paired primary-panel gains vs old graded, bank-only, and corresponding learned X and Z. Require exact identity on off and original sign controls.",
        arms=["adaptive", "graded", "bankOnly", "bankX", "bankZ", "gradedX", "gradedZ"],
        seed=946101,
    ), out


if __name__ == "__main__":
    m.io.save(m.file(9667, "compare"), *report())
