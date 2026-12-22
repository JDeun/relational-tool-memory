"""R7895. Integrate observation errors and noisy re-execution over fixed answers."""

import numpy as np
import rtm_repair_memopreciseaudit_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "d432247be163b413f34e0730c2b1d64b5c0a15f8175ab6570a4d6ad9e0883e1d"
COMMIT = "7331a33ea4a320505d9b58f107890c5f244e9f3e"
DEST = p.file(7895, "score")


def outcomes(v, x):
    if v.shape != (2, 64, 2, 2, 2, 17) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Unexpected votes")
    np.testing.assert_array_equal(x["rates"], p.RATES)
    np.testing.assert_array_equal(x["error"], p.ERROR)
    actions = x["action"]
    if actions.shape != (5, 4, 6, 3, 2) or not (actions >= 0).all():
        raise ValueError("Expected a nonnegative schedule")
    np.testing.assert_allclose(actions.sum((-1, -2)), 1, rtol=0, atol=1e-12)
    # The deployment policy is independent of observed values. Both
    # temporal orders have equal weight, so integrate them before scoring.
    avg = v.reshape(2, 16, 8, 2, 2, 17).mean(2)
    g = np.zeros((2, 16, 5, 4, 17, 6))
    early, late = p.RATES.T
    for slot in range(3):
        u = p.ERROR[None, :] if slot == 1 else early[:, None]
        w = p.ERROR[None, :] if slot == 2 else late[:, None]
        for swap in range(2):
            for t, h, b in np.ndindex(2, 2, 2):
                mass = (u if h != t else 1 - u) * (w if b != t else 1 - w) / 2
                weight = actions[..., slot, swap] * mass[..., None]
                i, j = (b, h) if swap else (h, b)
                points = (1 + (1 - 2 * t) * avg[:, :, i, j]) / 2
                g += np.einsum("mfr,abp->mfabrp", points, weight)
    return g


def evaluate(z, x):
    g = outcomes(z["vote"], x)
    mean = g.mean((2, 3))
    out = {
        "groups": g,
        "summary": mean.mean(1),
        "byError": g.mean((1, 2)),
        "acceptance": x["action"][:, :, :, 1:].sum((-1, -2)),
    }
    for index, prefix in [(5, ""), (0, "aug_")]:
        avg = mean[:, :, index]
        gain = avg[..., :1] - avg[..., [1, 2]]
        order = avg[..., 4:5] - avg[..., [0, 3]]
        lead = (
            mean[:, :, index : index + 1, 0] - mean[:, :, [8, 3, 6, 13, 14, 15, 16], 0]
        )
        a, b, c = adjusted(gain), adjusted(order), adjusted(lead)
        s = out["byError"][:, :, index]
        guard = np.stack([s[:, 0, 0] - s[:, 0, 1], s[:, -1, 0] - s[:, -1, 2]], -1)
        keep = (
            (gain.mean(1) >= 0.01).all(1)
            & (guard >= -0.01 - 1e-12).all(1)
            & (a <= 0.05).all(1)
        )
        sort = (order.mean(1) >= 0.01).all(1) & (b <= 0.05).all(1)
        superior = (lead.mean(1) >= 0.02).all(1) & (c <= 0.05).all(1)
        stats = {
            "gain": gain.mean(1),
            "order": order.mean(1),
            "lead": lead.mean(1),
            "guard": guard,
            "adjusted": a,
            "againstOrder": b,
            "againstDirect": c,
            "keep": keep,
            "sort": sort,
            "superior": superior,
        }
        out.update({prefix + k: value for k, value in stats.items()})
    return out


def report():
    if LOCK != PINS[7894]:
        raise ValueError("Changed schedules")
    return {
        "run": 7895,
        "registration": p.REG,
        "sources": [PINS[7885], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, original rates, third source error, readout, policy. Primary method 5 and secondary 0.",
    }, evaluate(io.load(src.file(7885, "policy"), PINS[7885]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
