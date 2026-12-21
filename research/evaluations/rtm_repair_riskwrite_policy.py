"""R6872. Freeze both probe-contingent target choices for internal and direct readers."""

import numpy as np
import rtm_repair_riskwrite_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6872, "policy")


def analytical(x):
    return (1 - x[..., 2]) * x[..., 0] + (1 - 2 * x[..., 2]) * x[..., 1]


def assemble(data, j, run):
    x = data["test"][j]
    external = data["external"][j]
    ro = data["row"][j]
    if (
        x.shape != (2, 128, 3, 8, 2, 4)
        or external.shape != (2, 128, 1, 8, 2, 4)
        or ro.shape != (2, 128, 8)
        or run["scores"].shape != (2, 2, 128, 3, 8, 2, 7)
    ):
        raise ValueError("Missing response panels")
    native = run["base"].astype(float)
    native = (native[:, 0] - native[:, 1])[ro][:, :, None, :, None]
    learned = run["scores"].mean(0, dtype=np.float64)
    rows = [
        learned[..., 0],
        learned[..., 1],
        learned[..., 2],
        analytical(x),
        x[..., 0] + x[..., 1],
        x[..., 0],
        native,
        learned[..., 3],
        learned[..., 4],
        analytical(external),
        learned[..., 5],
        learned[..., 6],
    ]
    z = np.stack(np.broadcast_arrays(*rows), axis=3)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite readout")
    np.testing.assert_array_equal(z[:, :, :, 0], z[:, :, :, 11])
    return z


def report():
    a = io.load(src.INPUT, PINS[6869])
    data = []
    for j, name in enumerate(src.MODELS):
        r = io.load(src.file(6870 + j, name), PINS[6870 + j])
        data.append(assemble(a, j, r))
    estimates = np.stack(data, axis=3)
    return {
        "run": 6872,
        "registration": REG,
        "sources": [PINS[n] for n in (6869, 6870, 6871)],
        "readers": src.READERS,
        "models": src.MODELS,
        "cases": src.CASES,
        "layout": "Signed scores after averaging seed logits. Positive means no change, tie retains the previous state. Selection by panel, batch, transfer, model, arm, ticket, probe response.",
    }, {"margin": estimates, "answers": (estimates < -1e-12).astype(np.uint8)}


if __name__ == "__main__":
    io.save(DEST, *report())
