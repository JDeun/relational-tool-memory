"""R5991. Execute confidence-matched alternatives without changing selected signs."""

import numpy as np
import rtm_clause_agreement as plan
import rtm_clause_isolate_score as old
import rtm_clause_outcome as task

d = plan.d
DEST = d.file(5991, "agreement-score")
CONTROLS = (5, 6, 2)


def compute(v):
    idx = np.argsort(d.feed.shuffle())[96:]
    choice = np.take(v["decisions"], idx, axis=3)
    response = task.execute(choice)
    mass = task.weights(v["q"])
    y = response["status"]
    cost = d.policy.p.COST[y] / 100 + (choice[..., 0, None] != 0) * 0.06
    pair = task.means(cost, mass)
    rates = np.stack(
        [task.means((y == k).astype(float), mass).mean(-1) for k in range(4)], -1
    )
    stats = task.old.compare(pair, rates)
    passes = stats["primary"] & stats["robust"]
    stats["keep"] = passes[:, CONTROLS].all(-1)
    stats["unique"] = stats["keep"] & passes[:, 1]
    stats["prediction"] = np.array(
        [
            np.array_equal(choice[:, 0], choice[:, 1]),
            (
                (stats["delta"][:, 5, 0] >= 0.005)
                & (rates[:, 0, 0, 2] <= rates[:, 5, 0, 2] + 1e-12)
            ).any(),
        ]
    )
    mask = np.take(v["agree"], idx, axis=1).reshape(2, 24, 4)
    if np.any(mask != mask[:, :, :1]):
        raise ValueError("Unstable memory agreement")
    return {
        **response,
        **stats,
        "choice": choice,
        "mass": mass,
        "pair": pair,
        "cost": pair.mean(-1),
        "rates": rates,
        "agreement": mask[:, :, 0],
    }


def report():
    v = d.io.load(plan.DEST, d.PINS[5990])
    for k, z in plan.report()[1].items():
        np.testing.assert_array_equal(v[k], z)
    out = compute(v)
    previous = d.io.load(old.DEST, d.PINS[5988])
    for k in (
        "choice",
        "status",
        "action",
        "calls",
        "bit",
        "pair",
        "receipts",
        "rates",
    ):
        np.testing.assert_array_equal(out[k][:, 5:], previous[k][:, [0, 4, 2, 8]])
    return {
        "run": 5991,
        "registration": plan.REG,
        "sources": [d.PINS[n] for n in (5988, 5990)],
        "arms": plan.ARMS,
        "models": d.feed.MODELS,
        "controls": CONTROLS,
        "candidate": bool(out["keep"].all()),
        "unique": bool(out["unique"].all()),
        "axes": "As R5982. Agreement is a boolean for each of 24 situations. Prediction gives exact action table equality and a gain over the original interaction.",
    }, out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
