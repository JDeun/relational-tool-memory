"""R6886. Compare central differences with autograd before reopening labels."""

import numpy as np
import rtm_repair_strength_run as src
from rtm_repair_binding_policy import contrast

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6886, "policy")
TIE = 1e-12


def decision(v):
    return (v > TIE).astype(np.int8) - (v < -TIE).astype(np.int8)


def relative(x, target):
    if target.shape[0] != 96 or x.shape != (3, *target.shape):
        raise ValueError("Bad panel alignment")
    base = target.reshape(2, -1)
    den = np.linalg.norm(base, axis=1)
    if not (den > 0).all():
        raise ValueError("Degenerate derivative")
    return np.linalg.norm((x - target).reshape(3, 2, -1), axis=-1) / den


def predict(raw, sweep):
    checks = sweep["ordinaryError"]
    if (
        checks.shape != (6,)
        or not ((checks >= 0) & (checks <= 0.002)).all()
        or not np.array_equal(sweep["ordinaryFirst"], sweep["ordinaryLast"])
    ):
        raise ValueError("Off-control drift")
    signed = sweep["signed"].astype(float)
    if signed.shape != (96, 2, 2, 3, 2, 2) or not np.isfinite(signed).all():
        raise ValueError("Expected finite signed logits")
    old = raw["signed"][:, :, :, 0].astype(float)
    logit_error = abs(signed[48:, :, :, 2] - old).max()
    if logit_error > 0.002:
        raise ValueError("20% logits changed")
    levels = np.asarray(src.LEVELS)
    coef = raw["coef"]
    length = np.linalg.norm(coef)
    factor = length / float(raw["scale"])
    if not length > 0 or not factor > 0:
        raise ValueError("Invalid fit")
    derivative = raw["gradient"].astype(float) @ (coef / length)
    direction = contrast(derivative)
    tangent = direction[48:] * factor - raw["offset"]
    delta = (signed[..., 0, 0] - signed[..., 0, 1]) - (
        signed[..., 1, 0] - signed[..., 1, 1]
    )
    slope = delta.transpose(3, 0, 1, 2) / (2 * levels[:, None, None, None])
    request = contrast(slope.transpose(1, 2, 3, 0)).T
    live = request * factor
    center = np.stack(
        (np.full(3, raw["offset"]), live[:, :48].mean(-1), np.zeros(3)), axis=1
    )
    score = live[:, None, 48:] - center[..., None]
    previous = contrast(old)
    orig = (
        (previous[:, 0, 0] - previous[:, 0, 1])
        - (previous[:, 1, 0] - previous[:, 1, 1])
    ) * factor / 0.4 - raw["offset"]
    np.testing.assert_array_equal(decision(orig), decision(score[2, 0]))
    clean = contrast(raw["base"][48:])
    off = clean[:, 0] - clean[:, 1]
    by_prompt = relative(slope, derivative)
    by_ticket = relative(request, direction)
    choices = decision(score)
    minority = np.minimum((choices > 0).sum(-1), (choices < 0).sum(-1))
    return {
        "slope": slope,
        "derivative": derivative,
        "delta": delta,
        "center": center,
        "score": score,
        "tangent": tangent,
        "off": off,
        "logitError": np.asarray(logit_error),
        "promptError": by_prompt,
        "ticketError": by_ticket,
        "minority": minority,
        "smallMatches": np.asarray(
            (by_prompt[0] <= 0.1).all() and by_ticket[0, 1] < by_ticket[2, 1] / 2
        ),
        "rescues": np.asarray([minority[0, 0] >= 8, minority[2, 1] >= 8]),
    }


def report():
    raw = io.load(src.PRIOR, PINS[6881])
    data = io.load(src.DEST, PINS[6885])
    return {
        "run": 6886,
        "registration": REG,
        "sources": [PINS[6881], PINS[6885]],
        "levels": src.LEVELS,
        "centers": ["trainingGradient", "trainingLive", "zero"],
        "layout": "Signs and scores by magnitude and threshold on 48 development requests. Display derivatives precede role and placement cancellation. Errors by magnitude and split. Rescues test only amplitude and only threshold, counting at least eight strict minority choices.",
    }, predict(raw, data)


if __name__ == "__main__":
    io.save(DEST, *report())
