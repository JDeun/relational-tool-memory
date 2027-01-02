"""R5988. Execute repairs using an isolated nonlinear term, preserving earlier controls."""

import numpy as np
import rtm_clause_isolate as plan
import rtm_clause_outcome as task

d = plan.d
DEST = d.file(5988, "isolate-score")
CONTROLS = (2, 3, 4, 5, 6)


def diagnose(v, idx):
    m = np.take(v["margins"], idx, axis=-1)
    answer = m[:, :, 0] * v["scale"][:, :, None]
    signed = answer * np.tile(d.SIGN, 24)
    hit = task.correctness(signed)
    diff = m[:, 0] - m[:, 3]
    err = (diff**2).sum((1, 2))
    energy = (m[:, 0] ** 2).sum((1, 2))
    return {
        "semantic": hit,
        "allFour": (hit.reshape(2, 7, 24, 4) == 1).all(-1),
        "normalizedMSE": err / energy,
        "residual": diff,
    }


def report():
    v = d.io.load(plan.DEST, d.PINS[5987])
    for k, x in plan.report()[1].items():
        np.testing.assert_array_equal(v[k], x)
    out = task.compute(v, diagnose)
    old = d.io.load(task.DEST, d.PINS[5982])
    for key in (
        "semantic",
        "choice",
        "action",
        "bit",
        "calls",
        "status",
        "receipts",
        "pair",
        "cost",
        "rates",
    ):
        np.testing.assert_array_equal(
            out[key][:, [2, 4, 5, 6]], old[key][:, [0, 4, 5, 6]]
        )
    out["keep"] = (out["primary"] & out["robust"])[:, CONTROLS].all(-1)
    right = out["semantic"].sum(-1)
    out["prediction"] = np.array(
        [(right[:, 0] - right[:, 1] >= 8).all(), (out["delta"][:, 2, 0] >= 0.005).any()]
    )
    return {
        "run": 5988,
        "registration": plan.REG,
        "sources": [d.PINS[n] for n in (5982, 5987)],
        "arms": plan.ARMS,
        "models": d.feed.MODELS,
        "controls": CONTROLS,
        "candidate": bool(out["keep"].all()),
        "axes": "R5982 layout. normalizedMSE is the held-out sum of squared residuals divided by interaction energy.",
    }, out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
