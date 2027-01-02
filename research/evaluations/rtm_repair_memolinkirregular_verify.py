"""R8166. Replay the fixed policy under independently reconstructed change points."""

import numpy as np
import rtm_repair_memolinkirregular_policy as p
from rtm_repair_memolinkstream_verify import verify

io, PINS = p.io, p.PINS
DEST = p.file(8166, "verify")


def segments(risk, side, points):
    n = np.zeros((2, 4), int)
    total = np.zeros((2, 4, 5))
    for i, track in enumerate(risk.reshape(32, 256, 5)):
        for j, section in enumerate(np.split(track, points[i])):
            tail = section[len(section) // 2 :]
            n[side[i], j] += len(tail)
            total[side[i], j] += tail.sum(0)
    return n, total / np.maximum(1, n[..., None])


def report():
    h = io.load(p.DEST, PINS[8164])
    d = io.load(p.source.DEST, PINS[8143])
    z = io.load(p.file(8165, "score"), PINS[8165])
    replay = verify(d, h, z, p)
    rng = np.random.default_rng(816405)
    side = rng.integers(2, size=32)
    points = rng.integers(49, size=(32, 3)) + [40, 104, 168]
    n, avg = segments(h["risk"][0], side, points)
    for k, v in {"direction": side, "bounds": points, "lateN": n}.items():
        np.testing.assert_array_equal(z[k], v)
    np.testing.assert_allclose(z["lateMean"], avg, rtol=0, atol=1e-12)
    return {
        "run": 8166,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8143, 8164, 8165)],
        "layout": "Replay every hidden shift, risk update and selected answer and verify the preregistered comparisons.",
    }, dict(**replay, lateMean=avg, lateN=n)


if __name__ == "__main__":
    io.save(DEST, *report())
