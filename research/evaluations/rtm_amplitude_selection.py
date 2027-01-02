"""R5915. Freeze a trust decision from the pre-write state of each display."""

import numpy as np
import rtm_amplitude_gate as selector
import rtm_direction_plan as previous

REG = "09d7a5abdca35a2a355aca15edaff11a974cb0e9"
pins = previous.pins
io = previous.io
DEST = previous.base.data.prior.file(5915, "amplitude-selection")


def signals(v, fold):
    t = np.tanh(v["signal"])
    d = v["directions"][fold].astype(float)
    h = v["lastH"].astype(float)
    c = (h * d).sum(1) / (np.linalg.norm(h, axis=-1) * np.linalg.norm(d, axis=-1))
    if not np.isfinite([t, c]).all():
        raise ValueError("Invalid display signal")
    return t, c


def report():
    x = io.load(previous.data.DEST, pins[5903])
    rows = []
    for i in range(2):
        v, _, _ = previous.read(i, x)
        t, c = signals(v, x["fold"])
        row = selector.gate(t, c, x["trainPairs"], x["fold"])
        np.testing.assert_array_equal(row["take"], (row["score"] > 0) & (t != 0))
        np.testing.assert_array_equal(
            row["take"],
            selector.gate(-t, -c, x["trainPairs"][:, ::-1].copy(), x["fold"])["take"],
        )
        rows.append({**row, "tanh": t, "cosine": c})
    return {
        "registration": REG,
        "run": 5915,
        "models": previous.p.MODELS,
        "sources": [pins[n] for n in (5903, 5904, 5905)],
        "axes": "take,score,tanh,cosine = model,display. coef = model,omitted development module (16 is full),feature. rms = model,omission.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
