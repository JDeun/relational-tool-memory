"""R7898. Compare how different audit histories change the decision to refresh."""

import numpy as np
import rtm_repair_memoprecisedrift_policy as p
from rtm_repair_memopreciseaudit_score import outcomes
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "dd49e6de7219c25eda2193380a2bb8c612ca49d8e81d9cc12b05ded84d2c4811"
COMMIT = "7331a33ea4a320505d9b58f107890c5f244e9f3e"
DEST = p.file(7898, "score")


def evaluate(z, x):
    if x["action"].shape != (2, 5, 4, 6, 3, 2):
        raise ValueError("Expected two history patterns")
    g = np.stack(
        [outcomes(z["vote"], {**x, "action": action}) for action in x["action"]], 2
    )
    result = {
        "groups": g,
        "summary": g.mean((1, 2, 3, 4)),
        "byHistory": g.mean((1, 3, 4)),
    }
    for index, prefix in [(5, ""), (0, "aug_")]:
        scores = g[..., index, :].mean((3, 4))
        avg = scores.mean(2)
        delta = avg[..., :1] - avg[..., [1, 2]]
        weight = avg[..., :1] - avg[..., 3:4]
        a, b = adjusted(delta), adjusted(weight)
        guard = (
            scores[..., 0] - np.stack([scores[:, :, 0, 1], scores[:, :, 1, 2]], -1)
        ).mean(1)
        keep = (
            (delta.mean(1) >= 0.005).all(1)
            & (a <= 0.05).all(1)
            & (guard >= -0.01 - 1e-12).all(1)
        )
        useful = (weight.mean(1) >= 0.005).all(1) & (b <= 0.05).all(1)
        stats = {
            "gain": delta.mean(1),
            "weight": weight.mean(1),
            "guard": guard,
            "adjusted": a,
            "againstAverage": b,
            "keep": keep,
            "useful": useful,
        }
        result.update({prefix + k: v for k, v in stats.items()})
    return result


def report():
    if LOCK != PINS[7897]:
        raise ValueError("Changed trust")
    return {
        "run": 7898,
        "registration": p.REG,
        "sources": [PINS[7885], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, history, existing rates, recheck error, readout, rule. Primary path 5 and secondary 0.",
    }, evaluate(io.load(src.file(7885, "policy"), PINS[7885]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
