"""R6552. Compare two single-channel writes and one sum-preserving recoding."""

import numpy as np
import rtm_repair_drift_stream as stream

io = stream.io
PINS = stream.PINS
REG = "b16d1feea55b4cae9b39dd68c89e57423383574c"
DEST = stream.data.file(6552, "channels")
RULES = ("relation", "individual", "sum")


def alternatives(parts):
    delta, r = parts.T
    denominator = 1 - r * r - delta * r
    if not np.isfinite(parts).all() or (denominator <= 1e-12).any():
        raise ValueError("Cannot invert incremental evidence")
    u = delta / denominator
    if abs(u).max() > 1 + 1e-12:
        raise ValueError("Invalid individual evidence")
    reconstructed = u * (1 - r * r) / (1 + u * r)
    np.testing.assert_allclose(reconstructed, delta, atol=1e-12, rtol=0)
    half = 0.5 * (r + delta)
    zero = np.zeros_like(r)
    return np.stack(
        [np.stack(pair, -1) for pair in ((zero, r), (u, zero), (half, half))]
    )


def report():
    v = io.load(stream.mass.previous.score.channel.DEST, PINS[6412])
    arms = alternatives(v["part"])
    np.testing.assert_array_equal(arms[2].sum(-1), v["part"].sum(-1))
    np.testing.assert_array_equal(arms[:, v["reverse"]], -arms)
    return {
        "run": 6552,
        "registration": REG,
        "sources": [PINS[6412]],
        "rules": RULES,
        "layout": "By representation, R6412 evidence index and channel. Inverted individual evidence is attenuated, before conditional combination with relation. Only the final write representation changes.",
    }, {"arms": arms}


if __name__ == "__main__":
    io.save(DEST, *report())
