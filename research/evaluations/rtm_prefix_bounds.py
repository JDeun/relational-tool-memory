"""R5881. Label-independent limits on gains for calibrated, fixed inspection policies."""

import numpy as np
import rtm_prefix_locks as locks
import rtm_prefix_plan as plan

REG = "a38bcdbe140253311e0151d3efd615609357ec6a"
LOCK = locks.PINS.get(5873)
io = plan.io
DEST = plan.data.file(5881, "bounds")


def bounds(p, m):
    # p and m end in (method, request), first method is the candidate.
    if (
        p.shape != m.shape
        or p.ndim < 2
        or p.shape[-2] < 2
        or not p.shape[-1]
        or m.dtype != bool
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Compare probability forecasts and boolean check schedules")
    err = (p[..., None] - np.arange(2)) ** 2
    risk = np.where(m[..., None], err + 0.04, 0.1875 + 0.25 * err)
    gain = risk[..., 1:, :, :] - risk[..., :1, :, :]
    lo = gain.min(-1).mean(-1)
    hi = gain.max(-1).mean(-1)
    return {
        "gain": gain,
        "lower": lo,
        "upper": hi,
        "reachableMean": hi >= 0.005,
        "changedChecks": (m[..., 1:, :] != m[..., :1, :]).sum(-1),
        "absoluteShift": np.abs(p[..., 1:, :] - p[..., :1, :]).mean(-1),
    }


def report():
    v = io.load(plan.DEST, LOCK)
    m = v["mask"][:, :, :3]
    prob = v["prob"][:, :3]
    np.testing.assert_array_equal(m[:, :, :, 0], m[:, :, :, 1])
    np.testing.assert_array_equal(prob[:, :, 1], 1 - prob[:, :, 0])
    raw = bounds(
        np.broadcast_to(prob[:, None, :, 0], m[:, :, :, 0].shape), m[:, :, :, 0]
    )
    assert not (raw["changedChecks"][:, 1]).any()
    return {
        "registration": REG,
        "run": 5881,
        "source": LOCK,
        "models": plan.MODELS,
        "arms": plan.ARMS[1:3],
        "rules": plan.RULES,
        "axes": "model, schedule, control. gain appends request and binary label. Minima and maxima relax all constraints on which labels co-occur.",
    }, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
