"""R7853. Test audit-informed trust against always using the fitted gate."""

import numpy as np
import rtm_repair_memopickrisk_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "65b9ca4f96a3dd8388b04139bbdbe55211f114d2496d9ee45fc988bc814d66ca"
COMMIT = "a8186e2d12427ce78f241e29bb81f8e156d1ad6f"
DEST = p.file(7853, "score")


def evaluate(z, x):
    v = z["vote"]
    older = x["older"]
    if (
        older.shape != (2, 64, 2, 2, 2, 2, 5, 4)
        or not ((older >= 0) & (older <= 1)).all()
    ):
        raise ValueError("Invalid switch probability")
    np.testing.assert_array_equal(x["drift"], p.DRIFT)
    np.testing.assert_array_equal(x["quality"], p.QUALITY)
    out = np.zeros((2, 2, 64, 2, 2, 5, 9))
    for t, e, f in np.ndindex(2, 2, 2):
        h, b = t ^ e, t ^ f
        wh = p.DRIFT if e else 1 - p.DRIFT
        wb = 1 - p.QUALITY if f else p.QUALITY
        weight = wh[:, None] * wb[None, :] / 2
        dec = v[:, :, :, h, b]
        simple = x["vote"][:, :, h, b]
        rate = older[:, None, :, :, h, b]
        old, check, base = (dec[None, ..., k, None, None, None] for k in [5, 6, 0])
        so, sn = (simple[None, None, ..., k, None, None, None] for k in [0, 1])

        def mix(a, b, fraction=rate[..., :1]):
            return b + fraction * (a - b)

        main = mix(old, base, rate)
        other = [
            np.broadcast_to(s, main.shape[:-1] + (1,))
            for s in [base, old, check, mix(old, check), mix(so, sn)]
        ]
        response = np.concatenate([main, *other], -1)
        out += weight[..., None] * (1 + (1 - 2 * t) * response) / 2
    g = out.reshape(2, 2, 16, 4, 2, 2, 5, 9).mean((3, 4))
    regimes = g.mean((2, 3, 4))
    m = g.mean((0, 3, 4))
    delta = m[:, :, :1] - m[:, :, [4, 1, 2]]
    path = m[:, :, :1] - m[:, :, 7:9]
    a, b = adjusted(delta), adjusted(path)
    keep = (
        (a <= 0.05).all(1)
        & (delta.mean(1) >= 0.01).all(1)
        & (regimes[..., 0] - regimes[..., 4] >= -0.005).all(0)
    )
    useful = (b <= 0.05).all(1) & (path.mean(1) >= 0.02).all(1)
    return {
        "groups": g,
        "summary": regimes,
        "gain": delta.mean(1),
        "contribution": path.mean(1),
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "useful": useful,
    }


def report():
    if PINS[7852] != LOCK:
        raise ValueError("Changed policy")
    return {
        "run": 7853,
        "registration": p.REG,
        "sources": [PINS[7843], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Regime, model, family, drift, quality, rule. Both observed versions, probes and audit counts integrated.",
    }, evaluate(io.load(src.file(7843, "policy"), PINS[7843]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
