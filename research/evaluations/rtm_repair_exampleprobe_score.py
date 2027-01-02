"""R7064. Compare the use of a single call on contradictory historical receipts."""

import numpy as np
import rtm_repair_exampleprobe_policy as src
from rtm_repair_aliasbind_score import Q
from rtm_repair_casewrite_score import CORRUPTION

io, PINS = src.io, src.PINS
DEST = src.file(7064, "score")
LOCK = "90984f4f5626263877edd4a565a35c12f2d6e0e21c17bd8667257dce789a920a"
COMMIT = "f7a611493b58edc385b66567abdd333efaf2fe0d"
CONFLICT = 2 * 0.1 * 0.9


def evaluate(roles, action, index):
    if roles.shape != (2, 9, 64) or action.shape != (2, 2, 2, 9, 64):
        raise ValueError("Expected two map observations per request")
    if any(not np.isin(y, (-1, 0, 1)).all() for y in (roles, action)):
        raise ValueError("Invalid endpoint sign")
    truth = 1 - 2 * index[:, 2]
    # Two correct minus two wrong historical receipts. A map switch reverses
    # their sign. Disagreement leaves no directional information.
    keep = (0.9**2 - 0.1**2) * (1 - 2 * Q)[:, None, None, None, None, None]
    checked = CONFLICT * (1 - 2 * CORRUPTION)[None, :, None, None, None, None]
    normal = (action[:, 0] - action[:, 1]) / 2
    rate = 0.5 + 0.5 * truth * (keep * roles + checked * normal)
    return rate


def compare(rate, index):
    def summarize(r):
        delta = (r[1] - r[0])[:, [0, 2]]
        unique = r[1, :, 0] - r[1, :, 1:8].max(-1)
        return delta, unique

    main = rate[1, 0]
    d, u = summarize(main.mean(-1))
    loo = [summarize(main[..., index[:, 0] != g].mean(-1)) for g in range(8)]
    leave, unique_leave = map(np.stack, zip(*loo, strict=True))
    low = summarize(rate[1, 1].mean(-1))[0]
    return {
        "delta": d,
        "uniqueDelta": u,
        "leave": leave,
        "uniqueLeave": unique_leave,
        "noisyDelta": low,
        "accepted": (d >= 0.05 - 1e-12) & (leave.min(0) > 1e-12) & (low > 1e-12),
        "unique": (u >= 0.01 - 1e-12) & (unique_leave.min(0) > 1e-12),
    }


def report():
    if LOCK != PINS[7063]:
        raise ValueError("Probe actions changed")
    panel = io.load(src.prev.DEST, PINS[7057])
    roles = io.load(src.prev.file(7060, "policy"), PINS[7060])["choice"][:, 0]
    old = io.load(src.prev.file(7061, "score"), PINS[7061])
    policy = io.load(src.DEST, LOCK)
    correct = (panel["example"] == policy["parsed"]).all(-1)
    index = panel["index"]
    rate = evaluate(roles, policy["action"], index)
    np.testing.assert_allclose(rate[:, 0, 0], old["rate"][:, 1, 0], atol=1e-12, rtol=0)
    role_rate = (1 + roles * (1 - 2 * index[:, 2])) / 2
    predicted = CONFLICT * (1 - 2 * CORRUPTION)[:, None, None, None] * (1 - role_rate)
    residual = rate[:, :, 1] - rate[:, :, 0] - predicted
    if correct.all() and not policy["failed"].any():
        np.testing.assert_allclose(residual, 0, atol=1e-12, rtol=0)
    return {
        "run": 7064,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7057, 7060, 7061, 7063)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Rate by change q, probe error, generic/example, model, R7060 reader, request. Delta columns for R7060 readers 0 and 2. Identity error assumes exact parsing and one valid desired result. Calls counted per request.",
    }, {
        "q": Q,
        "noise": CORRUPTION,
        "calls": np.array([CONFLICT, CONFLICT]),
        "correct": correct,
        "rate": rate,
        "roleRate": role_rate,
        "identityError": abs(residual).max(-1),
        "mean": rate.mean(-1),
        **compare(rate, index),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
