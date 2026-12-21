"""R6877. Predict without any hidden-width array or original model output."""

import numpy as np
import rtm_repair_gramread_cache as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6877, "policy")


def channel(theta, x):
    w, b, v, d = np.split(theta.astype(float), [16, 24, 40])
    inputs = np.stack((1 - 2 * x[..., 2], 4 * x[..., 3]), axis=-1)
    a = np.tanh(inputs @ w.reshape(8, 2).T + b)
    return x[..., :2] * np.tanh(a @ v.reshape(2, 8).T + d)


def read(rows, common, scaled):
    """For w=Kc, use ||h +/- w||^2 and K^T(h +/- w) only."""
    if (
        rows.shape != (*scaled.shape[:-1], 3)
        or common.shape != (8,)
        or scaled.shape[-1] != 2
    ):
        raise ValueError("Mismatched dimensions")
    g00, g01, g11, ba, bb, width, eps, cap = common
    if (
        not np.isfinite(common).all()
        or min(g00, g11, width, eps) <= 0
        or cap < 0
        or (rows[..., 0] < 0).any()
    ):
        raise ValueError("Malformed cache")
    norm2, z = rows[..., :1], rows[..., 1:]
    c = 0.05 * np.sqrt(norm2) * scaled * np.array([1 / np.sqrt(g00), -1 / np.sqrt(g11)])
    shift = c @ np.array([[g00, g01], [g01, g11]])
    common2 = norm2 + (shift * c).sum(-1, keepdims=True)
    cross = 2 * (z * c).sum(-1, keepdims=True)

    def logits(sign):
        length = common2 + sign * cross
        if (length < 0).any():
            raise ValueError("Negative squared length")
        y = (z + sign * shift) / np.sqrt(length / width + eps) + np.array([ba, bb])
        return cap * np.tanh(y / cap) if cap else y

    result = logits(1) - logits(-1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite terminal score")
    return 0.5 * (result[..., 0] - result[..., 1])


def report():
    # The only two input archives are the reduced cache and public adapter features.
    stats = io.load(src.DEST, PINS[6876])
    a = io.load(
        io.ROOT / "rtm-autoresearch-6869-prefix-repair-riskwrite-inputs.json",
        PINS[6869],
    )
    values = []
    for j in range(2):
        f = a["test"][j]
        if (
            f.shape != (2, 128, 3, 8, 2, 4)
            or a["row"][j].shape != (2, 128, 8)
            or not np.isin(a["row"][j], np.arange(24)).all()
        ):
            raise ValueError("Wrong test alignment")
        rows = stats["rows"][j, a["row"][j]]
        rows = np.broadcast_to(rows[:, :, None, :, None, :], (*f.shape[:-1], 3))
        values.append(
            [read(rows, stats["common"][j], channel(t, f)) for t in stats["theta"][j]]
        )
    z = np.asarray(values)
    return {
        "run": 6877,
        "registration": REG,
        "sources": [PINS[6876], PINS[6869]],
        "models": src.MODELS,
        "layout": "Symmetric signed score by model, seed, panel, environment, transfer, task and probe response. Answers by panel, environment, transfer, model, task, response after averaging both seeds.",
    }, {
        "score": z,
        "answers": (z.mean(1) < -1e-12).astype(np.uint8).transpose(1, 2, 3, 0, 4, 5),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
