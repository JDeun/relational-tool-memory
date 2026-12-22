"""R7910. Evaluate selective re-execution without changing observation times."""

import numpy as np
import rtm_repair_memomasknumskip_policy as p
from rtm_repair_memomasknumorder_score import outcomes
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "b3f8fb7d6962b2789df241e892990923d4160589ad31df8d0f9986ab3f977863"
COMMIT = "a967d7c06ab050e9282ee64d0bf50314c5b7d96d"
DEST = p.file(7910, "score")


def evaluate(z, x):
    if x["action"].shape != (5, 4, 6, 3, 2):
        raise ValueError("Wrong arm count")
    g = outcomes(z["vote"], x)
    mean = g.mean((2, 3))
    calls = x["action"][:, :, :, 1:].sum((-1, -2))
    out = {
        "groups": g,
        "summary": mean.mean(1),
        "byError": g.mean((1, 2)),
        "calls": calls,
    }
    for index, prefix in [(3, ""), (0, "mask_")]:
        avg = mean[:, :, index]
        gain = avg[..., :1] - avg[..., 1:4]
        lead = (
            mean[:, :, index : index + 1, 0]
            - mean[:, :, [4, 5, 6, 7, 14, 8, 9, 10, 11, 15, 12, 16, 17, 18], 0]
        )
        a, b = adjusted(gain), adjusted(lead)
        s = out["byError"][:, :, index]
        guard = np.stack([s[:, 0, 0] - s[:, 0, 2], s[:, -1, 0] - s[:, -1, 3]], -1)
        keep = (
            (gain.mean(1) >= 0.005).all(1)
            & (guard >= -0.01 - 1e-12).all(1)
            & (a <= 0.05).all(1)
            & (calls[:, :, 0].mean() <= calls[:, :, 1].mean() + 1e-12)
        )
        superior = (lead.mean(1) >= 0.02).all(1) & (b <= 0.05).all(1)
        stats = {
            "gain": gain.mean(1),
            "lead": lead.mean(1),
            "guard": guard,
            "adjusted": a,
            "againstDirect": b,
            "keep": keep,
            "superior": superior,
        }
        out.update({prefix + k: value for k, value in stats.items()})
    return out


def report():
    if LOCK != PINS[7909]:
        raise ValueError("Changed schedules")
    return {
        "run": 7910,
        "registration": p.REG,
        "sources": [PINS[7903], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, original rates, verification error, readout, policy. Optional call with reader sensitivity. Primary 3, secondary 0.",
    }, evaluate(io.load(src.file(7903, "policy"), PINS[7903]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
