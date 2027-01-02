"""R7892. Preserve the information budget when updating the most recent slot."""

import numpy as np
import rtm_repair_memopreciselast_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "688961d1364006d8d98618fa615cac04011de7aca96f804445e9fca5a58e32ee"
COMMIT = "7331a33ea4a320505d9b58f107890c5f244e9f3e"
DEST = p.file(7892, "score")


def outcomes(v, x):
    a, b = x["rates"].T
    out = np.zeros((2, 64, 2, 5, 17, 6))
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
    return out.reshape(2, 16, 8, 5, 17, 6).mean(2), moved.reshape(16, 8, 5, 6).mean(1)


def evaluate(z, x):
    v = z["vote"]
    if v.shape != (2, 64, 2, 2, 2, 17) or not np.isin(v, [-1, 0, 1]).all():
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
    metrics = {"groups": g, "swapRate": s, "summary": mean.mean(1)}
    for index, prefix in [(5, ""), (0, "aug_")]:
        avg = mean[:, :, index]
        delta = avg[..., :1] - avg[..., [1, 5]]
        select = avg[..., :1] - avg[..., [2, 3]]
        lead = (
            mean[:, :, index : index + 1, 0] - mean[:, :, [8, 3, 6, 13, 14, 15, 16], 0]
        )
        a, b, c = adjusted(delta), adjusted(select), adjusted(lead)
        impact = (g[..., index, 0] - g[..., index, 1]).mean(1)
        keep = (
            (delta.mean(1) >= 0.01).all(1)
            & (impact >= -0.01).all(1)
            & (a <= 0.05).all(1)
        )
        useful = (select.mean(1) >= 0.01).all(1) & (b <= 0.05).all(1)
        superior = (lead.mean(1) >= 0.02).all(1) & (c <= 0.05).all(1)
        stats = {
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
        metrics.update({prefix + k: value for k, value in stats.items()})
    return metrics


def report():
    if LOCK != PINS[7891]:
        raise ValueError("Changed schedules")
    return {
        "run": 7892,
        "registration": p.REG,
        "sources": [PINS[7885], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, regime, readout, policy. Primary readout 5 (previous learned gate). Secondary readout 0 (aug_). Swap rate conditional on actual selected observation.",
    }, evaluate(io.load(src.file(7885, "policy"), PINS[7885]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
