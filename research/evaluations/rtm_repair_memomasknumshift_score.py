"""R7913. Evaluate skipped and accepted rechecks after a hidden change of source."""

import numpy as np
import rtm_repair_memomasknumshift_policy as p
from rtm_repair_memomasknumorder_score import outcomes
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "f041d7001e70fc41e57db8a0ad0fc62421e21901d0b9add37d3fbbd4b4412ce2"
COMMIT = "a967d7c06ab050e9282ee64d0bf50314c5b7d96d"
DEST = p.file(7913, "score")


def evaluate(z, x):
    if x["action"].shape != (2, 5, 4, 6, 3, 2):
        raise ValueError("Wrong schedules")
    g = np.stack([outcomes(z["vote"], {**x, "action": a}) for a in x["action"]], 2)
    calls = x["action"][..., 1:, :].sum((-1, -2))
    out = {
        "groups": g,
        "summary": g.mean((1, 2, 3, 4)),
        "byHistory": g.mean((1, 3, 4)),
        "byError": g.mean((1, 3)),
        "calls": calls,
    }
    for index, prefix in [(3, ""), (0, "mask_")]:
        avg = g[..., index, :].mean((3, 4))
        recent = avg[..., 2] - avg[..., 1]
        mix = avg.mean(2)
        gain = mix[..., :1] - mix[..., 1:4]
        a, b = adjusted(recent[..., 1:]), adjusted(gain)
        keep = (
            (recent[:, :, 1].mean(1) >= 0.01)
            & (a[:, 0] <= 0.05)
            & (recent[:, :, 0].mean(1) >= -0.01 - 1e-12)
        )
        adopt = (gain.mean(1) >= 0.005).all(1) & (b <= 0.05).all(1)
        stats = {
            "recent": recent.mean(1),
            "gain": gain.mean(1),
            "adjusted": a,
            "againstSimple": b,
            "keep": keep,
            "adopt": adopt,
        }
        out.update({prefix + k: value for k, value in stats.items()})
    return out


def report():
    if LOCK != PINS[7912]:
        raise ValueError("Changed forecasts")
    return {
        "run": 7913,
        "registration": p.REG,
        "sources": [PINS[7903], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, stable or reversed history, original rates, recheck error, readout, rule. Primary path 3, secondary 0.",
    }, evaluate(io.load(src.file(7903, "policy"), PINS[7903]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
