"""R7877. Preserve the information budget when updating the most recent slot."""

import numpy as np
import rtm_repair_memoreviselatest_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "06b1d4ddb7241b392bde17b2241e760ff490bada6f31ee04d0307259bd2e5a31"
COMMIT = "046edf31fd6b122d651e0abb41b79ff89d60cbec"
DEST = p.file(7877, "score")


def outcomes(v, x):
    a, b = x["rates"].T
    out = np.zeros((2, 64, 2, 5, 15, 6))
    moved = np.zeros((64, 2, 5, 6))
    last = x["last"]
    # With the chronological control neither action moves the observed text.
    swap_old = last
    swap_check = 1 - last
    swap_check[1] = 0
    reverse = v[:, :, ::-1].swapaxes(3, 4)
    for t, e, f in np.ndindex(2, 2, 2):
        h, j = t ^ e, t ^ f
        w = (a if e else 1 - a) * (b if f else 1 - b) / 2
        q = x["older"][:, :, h, j]
        for old, new, prob, swap in [(t, j, q, swap_old), (h, t, 1 - q, swap_check)]:
            x0 = v[:, :, :, old, new, :, None]
            x1 = reverse[:, :, :, old, new, :, None]
            points = (1 + (1 - 2 * t) * (x0 + (x1 - x0) * swap)) / 2
            mass = prob * w[:, None]
            out += points[:, :, :, None] * mass[None, :, :, :, None, :]
            moved += mass * swap
    return out.reshape(2, 16, 8, 5, 15, 6).mean(2), moved.reshape(16, 8, 5, 6).mean(1)


def evaluate(z, x):
    v = z["vote"]
    if v.shape != (2, 64, 2, 2, 2, 15) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Unexpected votes")
    np.testing.assert_array_equal(x["rates"], p.probe.RATES)
    g, s = outcomes(v, x)
    np.testing.assert_allclose(
        s[..., [1, 3, 5]],
        np.broadcast_to([0, 0.5, 0.5], (16, 5, 3)),
        atol=1e-12,
        rtol=0,
    )
    mean = g.mean(2)
    avg = mean[:, :, 5]
    delta = avg[..., :1] - avg[..., [1, 5]]
    select = avg[..., :1] - avg[..., [2, 3]]
    lead = mean[:, :, 5:6, 0] - mean[:, :, [3, 6, 7, 12, 13, 14], 0]
    a, b, c = adjusted(delta), adjusted(select), adjusted(lead)
    impact = (g[..., 5, 0] - g[..., 5, 1]).mean(1)
    keep = (
        (delta.mean(1) >= 0.01).all(1) & (impact >= -0.01).all(1) & (a <= 0.05).all(1)
    )
    useful = (select.mean(1) >= 0.01).all(1) & (b <= 0.05).all(1)
    superior = (lead.mean(1) >= 0.02).all(1) & (c <= 0.05).all(1)
    return {
        "groups": g,
        "swapRate": s,
        "summary": mean.mean(1),
        "gain": delta.mean(1),
        "selection": select.mean(1),
        "lead": lead.mean(1),
        "impact": impact,
        "adjusted": a,
        "againstChoice": b,
        "againstDirect": c,
        "keep": keep,
        "useful": useful,
        "superior": superior,
    }


def report():
    if LOCK != PINS[7876]:
        raise ValueError("Changed schedules")
    return {
        "run": 7877,
        "registration": p.REG,
        "sources": [PINS[7861], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, regime, readout, policy. Primary readout 5 (previous learned gate). Swap rate conditional on actual selected observation.",
    }, evaluate(io.load(src.file(7861, "policy"), PINS[7861]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
