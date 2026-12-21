"""R6847. Priority predictions for previously unobserved handovers."""

import numpy as np
import rtm_repair_impulse_data as prior
import rtm_repair_pairwrite_data as src
from rtm_repair_impulse_policy import contrast

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6847, "policy")


def predict(old, new, pairs):
    if not np.array_equal(np.sort(pairs.ravel()), np.arange(48)) or pairs.shape != (
        24,
        2,
    ):
        raise ValueError("Expected exhaustive pairs")
    if new["ordinaryError"].shape != (6,) or new["ordinaryError"].max() > 0.002:
        raise ValueError("Bypass mismatch")
    np.testing.assert_array_equal(new["ordinaryFirst"], new["ordinaryLast"])
    train = contrast(old["gradient"][48:]).reshape(48, -1)
    test = contrast(new["gradient"]).reshape(48, -1)
    if train.shape != test.shape:
        raise ValueError("Layer mismatch")
    f = contrast(new["signed"])
    z = (f[:, 0, 0] - f[:, 0, 1] - f[:, 1, 0] + f[:, 1, 1]) * np.linalg.norm(
        new["coef"]
    ) / (0.1 * new["scale"]) - new["offset"]
    tangent = test @ new["coef"].ravel() / new["scale"] - new["offset"]
    center = train.mean(0)
    s = np.linalg.norm(train - center) / np.sqrt(48)
    if not s > 0:
        raise ValueError("No training signal")
    design = (train - center) / s
    targets = np.empty(48)
    targets[pairs] = [1.0, -1.0]
    b = design.T @ np.linalg.solve(design @ design.T + np.eye(48), targets)
    plain = (test - center) @ b / s
    past = test @ old["coef"].ravel() / old["scale"]
    clean = contrast(new["base"])
    logits = np.stack(
        (
            2 * z,
            2 * tangent,
            2 * plain,
            2 * past,
            clean[:, 0] - clean[:, 1],
            np.zeros(48),
        )
    )
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite scores")
    return {
        "logit": logits,
        "probability": np.exp(-np.logaddexp(0, -logits)),
        "unpairedCoef": b,
        "unpairedScale": s,
    }


def report():
    pairs = io.load(src.DEST, PINS[6844])["trainPairs"]
    rows = []
    for j, m in enumerate(src.MODELS):
        old = io.load(prior.file(6836 + j, m), PINS[6836 + j])
        new = io.load(src.file(6845 + j, m), PINS[6845 + j])
        rows.append(predict(old, new, pairs))
    out = {
        k: np.stack([r[k] for r in rows])
        for k in ("logit", "probability", "unpairedScale")
    }
    for name, r in zip(src.MODELS, rows, strict=True):
        out[name + "UnpairedCoef"] = r["unpairedCoef"]
    return {
        "run": 6847,
        "registration": REG,
        "sources": [PINS[n] for n in (6836, 6837, 6844, 6845, 6846)],
        "models": src.MODELS,
        "readers": src.READERS,
        "layout": "Log odds and probability of prioritizing option zero in canonical placement, by model, estimator and unseen request. Historical unpaired coefficients by model. No test pairing supplied.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
