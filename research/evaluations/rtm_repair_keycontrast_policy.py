"""R7396. Cancel fixed answer preferences and isolate language transfer."""

import numpy as np
import rtm_repair_keyuse_policy as old

io, PINS, src = old.io, old.PINS, old.src
REG = "2de151589cfed6d9a8dd3d8438d14e2234992c66"
SOURCES = (7390, 7391, 7392, 7393)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-keycontrast-{label}.json"


DEST = file(7396, "policy")


def ridge(calibration, hidden, language):
    x = hidden.astype(float)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    left, right = calibration[:, 2:4].T
    bits = np.arange(256)[None, :] >> calibration[:, 0, None]
    labels = (1 - 2 * (left ^ right))[:, None] * (1 - 2 * (bits % 2))

    def predict(take, y):
        kernel = x @ x[take].T
        weight = np.linalg.solve(kernel[take] + 0.1 * np.eye(len(take)), y[take])
        v = kernel[64:] @ weight
        return old.sign(v[::2] - v[1::2])

    null = predict(np.arange(64), labels)
    split = np.stack(
        [predict(np.flatnonzero(calibration[:, 1] == j), labels[:, 0]) for j in (0, 1)],
        1,
    )
    codes = np.column_stack(
        (
            null[:, 0],
            split[np.arange(128), language],
            split[np.arange(128), 1 - language],
        )
    )
    return np.stack((codes, -codes), axis=1), null


def bank(calibration, language, x, j):
    if j not in range(9) or calibration.shape != (64, 4) or language.shape != (128,):
        raise ValueError("Missing calibration or selection")
    scores = x["logits"].astype(float)
    margin = scores[:, 64:, 0] - scores[:, 64:, 1]
    paired = margin[:, ::2] - margin[:, 1::2]

    def choices(i):
        m = paired[i : i + 2].T
        return old.sign(np.stack((m, m - paired[0, :, None], m - m[:, ::-1]), -1))

    direct, null = ridge(calibration, x["hidden"], language)
    return np.concatenate((choices(1), choices(3 + 2 * j), direct), axis=-1), null


def inputs():
    return (
        io.load(src.DEST, PINS[7390]),
        [
            io.load(src.file(n, name), PINS[n])
            for n, name in enumerate(src.MODELS, 7391)
        ],
        io.load(old.DEST, PINS[7393]),
    )


def report():
    d, x, z = inputs()
    v, u = map(
        np.stack,
        zip(
            *[
                bank(d["route"][:64, :4], d["route"][64::2, 1], r, k)
                for r, k in zip(x, z["selected"], strict=True)
            ],
            strict=True,
        ),
    )
    np.testing.assert_array_equal(
        v[..., [0, 3, 6]], np.take(z["votes"][:, 32:], [1, 3, 2], axis=-1)
    )
    return {
        "run": 7396,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Holdout only. Votes by model, event, key, method: explicit and internal raw/neutral-subtracted/other-key-subtracted then full, within and across language ridge. Null uses 8 item-level calibration sign flips, least significant bit item zero.",
    }, {"votes": v, "null": u}


if __name__ == "__main__":
    io.save(DEST, *report())
