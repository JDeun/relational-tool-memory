"""R5893. Match the exact per-display tanh before aggregating the external signal."""

import numpy as np
import rtm_retrieval_plan as base

REG = "a1d3c6d6bbf1167eb36c26531a65c2b685ab79fd"
io = base.io
DEST = base.data.prior.file(5893, "nonlinear-plan")


def prepare(raw, first):
    s = raw["signal"]
    if s.shape != (224,) or not np.isfinite(s).all():
        raise ValueError("Malformed read")
    order = base.data.prior.old.orders()[1]
    z = base.primary.pred.cal.balanced(
        base.primary.pred.ridge.grouped(np.tanh(s), order)
    )
    external = base.blend.fit(first["score"][1], z)
    p = np.stack([first["prob"][0], external["prob"]])
    draws = base.primary.inspect.plan(p)
    np.testing.assert_array_equal(draws["mask"][0], first["mask"][0, 0])
    np.testing.assert_array_equal(draws["mask"][:, 0], draws["mask"][:, 1])
    return {
        **external,
        "prob": p,
        "tanh": z,
        "mask": np.stack([draws["mask"], first["mask"][1, :2]]),
    }


def report():
    lock = base.locks.PINS[5890]
    first = io.load(base.DEST, lock)
    rows = []
    for i in range(2):
        raw, _ = base.load(i)
        rows.append(prepare(raw, {k: v[i] for k, v in first.items()}))
    return {
        "registration": REG,
        "run": 5893,
        "source": lock,
        "arms": ["internal", "tanhExternal"],
        "rules": base.primary.RULES,
        "models": base.primary.MODELS,
        "axes": "prob and mask retain both methods. Other arrays refer to the external mixture only.",
    }, {k: np.stack([v[k] for v in rows]) for k in rows[0]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
