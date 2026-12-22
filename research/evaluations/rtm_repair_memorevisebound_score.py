"""R7871. Test the expected-loss bound and paired accuracy under reversals."""

import numpy as np
import rtm_repair_memorevisebound_policy as p
from rtm_repair_memoretrust_score import adjusted
from rtm_repair_memorevise_score import regime
from rtm_repair_memoreviseorder_score import OTHER

io, PINS, src = p.io, p.PINS, p.src
LOCK = "0b0b0b8b31634f0e4e6e4329220d289ab9ace467828f158de0188b5112623e7e"
COMMIT = "541f04dff534629eda05eef0a7f3265f0a69265f"
DEST = p.file(7871, "score")


def evaluate(z, x):
    v = z["vote"]
    if v.shape != (2, 64, 2, 2, 2, 15) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid votes")
    np.testing.assert_array_equal(x["rates"], p.RATES)
    q = x["reverse"]
    t = int(x["threshold"])
    if (
        q.shape != (5, 6)
        or not ((q >= 0) & (q <= 1)).all()
        or not x["upper"][t - 1] <= 0.01
    ):
        raise ValueError("Invalid threshold")
    c, d = regime(v, 0, 0), regime(v, 1, 0)
    a, b = p.RATES.T[:, :, None]
    original = (1 - a - b) * c[:, :, None] + (a - b) * d[:, :, None] + b
    swap = (1 - a - b) * c[:, :, None] + (b - a) * d[:, :, None] + a
    for s, ref in [(v, original), (v[:, :, ::-1].swapaxes(3, 4), swap)]:
        np.testing.assert_allclose(
            ref, np.stack([regime(s, *r) for r in p.RATES], 2), atol=1e-12, rtol=0
        )
    g = original[..., None] + (swap - original)[..., None] * q[:, None, :]
    impact = g[..., 0] - g[..., 1]
    if abs(impact[:, :, [0, 2, 4]]).max() > x["upper"][t - 1] + 1e-12:
        raise ValueError("Exceeded chronological loss bound")
    m = g.mean(2)
    gain = np.stack([impact[..., 0].mean(2), impact[:, :, [1, 3], 0].mean(2)], -1)
    lead = m[:, :, :1, 0] - m[:, :, OTHER, 0]
    gap = (m[:, :, 0, 0] - m[:, :, 0, 2]).mean(1)
    adj, direct = adjusted(gain), adjusted(lead)
    keep = (
        (gain.mean(1) >= [0.01, 0.02]).all(1) & (gap >= -0.005) & (adj <= 0.05).all(1)
    )
    superior = (lead.mean(1) >= 0.02).all(1) & (direct <= 0.05).all(1)
    return {
        "groups": g,
        "summary": m.mean(1),
        "clean": c,
        "wrong": d,
        "gain": gain.mean(1),
        "lead": lead.mean(1),
        "gap": gap,
        "adjusted": adj,
        "againstDirect": direct,
        "keep": keep,
        "superior": superior,
    }


def report():
    if PINS[7870] != LOCK:
        raise ValueError("Threshold changed")
    return {
        "run": 7871,
        "registration": p.REG,
        "sources": [PINS[7861], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, error regime, readout, audit rule. Clean and earlier-wrong reference points by model, family and readout.",
    }, evaluate(io.load(src.file(7861, "policy"), PINS[7861]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
