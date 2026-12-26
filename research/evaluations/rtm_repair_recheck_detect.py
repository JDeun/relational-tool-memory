"""R6507. Count direct detections under uniform sign permutations."""

import numpy as np
import rtm_repair_recheck_score as score

policy = score.policy
io = policy.io
PINS = policy.PINS
REG = "f4df25b89830d31ce140f1ab3f89fbb07f23f1e1"
DEST = policy.match.file(6507, "detect")


def resolved(inspection, gate):
    # Sum observations reached from each possible actual single-source fault.
    pair = np.zeros(inspection.shape[:-1])
    for i, flip in enumerate(policy.FLIPS):
        pair += inspection[..., np.arange(4) ^ flip, i] / 2
    denom = inspection.shape[1] * inspection.shape[-2] * inspection.shape[-3]
    return np.einsum("ktgdv,pt->kgp", pair, gate.astype(float), optimize=False) / denom


def report():
    q = io.load(policy.DEST, PINS[6504])["inspect"]
    g = io.load(score.core.score.DEST, PINS[6498])["gate"][:, 0]
    result = io.load(score.DEST, PINS[6505])["values"]
    rates = result[:, :, :, 0, 0, :, 2:]
    detect = (
        np.stack([resolved(i, k) for i, k in zip(q, g, strict=True)])[:, None]
        * score.ERROR[None, :, None, None, None]
    )
    expected = rates * score.ERROR[None, :, None, None, None] / 2
    np.testing.assert_allclose(detect, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        rates[:, :, 3:5], rates[:, :, [5, 5]], atol=1e-12, rtol=0
    )
    return {
        "run": 6507,
        "registration": REG,
        "freeze": score.core.score.FREEZE,
        "sources": [PINS[i] for i in (6498, 6504, 6505)],
        "layout": "Direct detection and check probability by model, error, policy, population, action or report. No division by zero when the gate is always closed.",
    }, {"detect": detect, "rate": rates, "error": abs(expected - detect)}


if __name__ == "__main__":
    io.save(DEST, *report())
