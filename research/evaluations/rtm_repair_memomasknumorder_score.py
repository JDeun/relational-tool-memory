"""R7907. Integrate observation errors and noisy re-execution over fixed answers."""

import numpy as np
import rtm_repair_memomasknumorder_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "d6fa6166dcc2731b568e4923f81e98b8aef36794c2c83e2eee8e99e93961e9fc"
COMMIT = "a967d7c06ab050e9282ee64d0bf50314c5b7d96d"
DEST = p.file(7907, "score")


def outcomes(v, x):
    if v.shape != (2, 64, 2, 2, 2, 19) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Unexpected votes")
    np.testing.assert_array_equal(x["rates"], p.RATES)
    np.testing.assert_array_equal(x["error"], p.ERROR)
    actions = x["action"]
    if (
        actions.shape not in ((5, 4, 6, 3, 2), (5, 4, 7, 3, 2))
        or not (actions >= 0).all()
    ):
        raise ValueError("Expected a nonnegative schedule")
    np.testing.assert_allclose(actions.sum((-1, -2)), 1, rtol=0, atol=1e-12)
    # The deployment policy is independent of observed values. Both
    # temporal orders have equal weight, so integrate them before scoring.
    avg = v.reshape(2, 16, 8, 2, 2, 19).mean(2)
    g = np.zeros((2, 16, 5, 4, 19, actions.shape[2]))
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
    if x["action"].shape[2] != 7:
        raise ValueError("Incomplete controls")
    g = outcomes(z["vote"], x)
    mean = g.mean((2, 3))
    out = {
        "groups": g,
        "summary": mean.mean(1),
        "byError": g.mean((1, 2)),
        "acceptance": x["action"][:, :, :, 1:].sum((-1, -2)),
    }
    for index, prefix in [(3, ""), (0, "mask_")]:
        avg = mean[:, :, index]
        gain = avg[..., 4:5] - avg[..., [6, 5]]
        order = avg[..., 4:5] - avg[..., [0, 3]]
        lead = (
            mean[:, :, index : index + 1, 4]
            - mean[:, :, [4, 5, 6, 7, 14, 8, 9, 10, 11, 15, 12, 16, 17, 18], 4]
        )
        a, b, c = adjusted(gain), adjusted(order), adjusted(lead)
        s = out["byError"][:, :, index]
        guard = np.stack([s[:, 0, 4] - s[:, 0, 5], s[:, -1, 4] - s[:, -1, 6]], -1)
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
    if LOCK != PINS[7906]:
        raise ValueError("Changed schedules")
    return {
        "run": 7907,
        "registration": p.REG,
        "sources": [PINS[7903], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, original rates, third source error, readout, policy. Primary method 3 and secondary 0.",
    }, evaluate(io.load(src.file(7903, "policy"), PINS[7903]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
