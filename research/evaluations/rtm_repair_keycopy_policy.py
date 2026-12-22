"""R7402. Freeze copy selection, direct text controls and two-pass contrasts."""

import numpy as np
import rtm_repair_keycopy_data as src
import rtm_repair_keyuse_policy as old

io, PINS, REG = src.io, src.PINS, src.REG
SOURCES = (7384, 7399, 7400, 7401)
DEST = src.file(7402, "policy")
guard = old.guard


def fit(calibration, x):
    logits = x["logits"]
    if logits.shape != (25, 320, 2):
        raise ValueError("Missing number control")
    y = old.train(calibration, logits[:23], x["hidden"])
    m = logits[..., 0].astype(float) - logits[..., 1].astype(float)
    d = m[:, ::2] - m[:, 1::2]

    def contrast(i):
        first = old.sign(d[i] - d[i + 1])
        return np.stack((first, -first), -1)

    extra = np.stack(
        (
            old.sign(d[23:25]).T,
            contrast(1),
            contrast(3 + 2 * int(y["selected"])),
            contrast(23),
        ),
        axis=-1,
    )
    return {**y, "votes": np.concatenate((y["votes"], extra), -1)}


def inputs():
    d = io.load(src.DEST, PINS[7399])
    x = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7400)]
    return d, x, io.load(guard.DEST, PINS[7384])


def report():
    d, x, z = inputs()
    rows = [fit(d["route"][:64, :4], r) for r in x]
    gate = np.stack([old.checks(r) for r in x])
    return {
        "run": 7402,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "R7393 with copy and text name replacing the two numeric channels. Added one-pass text number, two-pass text name, copy, and number. Selection uses prior eight calibration pairs only.",
    }, {
        **{k: np.stack([row[k] for row in rows]) for k in rows[0]},
        "checks": gate,
        "passed": (gate <= 1e-5).all(1),
        "cross": old.route_keys(z, d["key"]),
        "allow": z["allow"][:, 1],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
