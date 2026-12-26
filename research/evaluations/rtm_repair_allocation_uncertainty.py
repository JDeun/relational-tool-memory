"""R6511. Delete whole formulation pairs or resample matched history blocks."""

import numpy as np
import rtm_repair_allocation_score as run

p = run.p
io = p.io
PINS = p.PINS
DEST = p.file(6511, "uncertainty")


def removed(x):
    if x.shape[-1] < 2:
        raise ValueError("Need multiple independent draws")
    return (x.sum(-1, keepdims=True) - x) / (x.shape[-1] - 1)


def jackknife(prob, conflict, agreement):
    # Last axis is an independent draw. Refit both constant budgets when
    # leaving it out, including the kink at a half.
    def weights(z):
        return (2 * z).clip(0, 1), (2 * z - 1).clip(0, 1)

    high, low = weights(prob)
    fixed = removed(prob)
    high_const, low_const = weights(fixed)
    return np.stack(
        [
            removed(prob * (conflict + agreement)),
            fixed * removed(conflict + agreement),
            removed(high * conflict + low * agreement),
            high_const * removed(conflict) + low_const * removed(agreement),
        ]
    )


def differences(x):
    return np.stack([x[i] - x[j] for i, j in run.COMPS])


def sensitivity(head, gate, target, c, old, new, family):
    # Per-ticket gain when one can inspect, split by the observed signs.
    edge = np.where(target[:, None, None, None] == 0, c[..., 0], -c[..., 1])
    credit = np.zeros((2, *head.shape[:-1]))
    direct = np.zeros((4, *head.shape[:-1]))
    for j, flip in enumerate(run.prev.policy.FLIPS):
        order = np.arange(4) ^ flip
        value = (
            0.2 * 0.21375 * gate[:, None, None, None] * edge * (head - head[..., order])
        )
        credit += (value * old[3:5, ..., order, j]).mean(-1)
        direct += (value * new[..., order, j]).mean(-1)
    prob = old[0].sum(-1).mean(-1)
    samples = jackknife(prob, *credit).mean(1)
    diff = differences(samples)
    n = diff.shape[-1]
    se = np.sqrt((n - 1) * diff.var(-1))
    raw = differences(direct)
    leave = np.stack([raw[:, family != g].mean((1, 3)) for g in np.unique(family)], -1)
    return {"mean": raw.mean((1, 3)), "se": se, "leave": leave, "jack": diff}


def report():
    k, u, sign, c = run.prev.core.inputs()
    old = io.load(run.prev.policy.DEST, PINS[6504])
    new = io.load(p.DEST, PINS[6509])
    y = io.load(run.DEST, PINS[6510])
    rows = []
    for m in range(2):
        rows.append(
            [
                sensitivity(
                    h[0],
                    k["gate"][m, 0, 0],
                    u["topic"],
                    c,
                    old["inspect"][m],
                    new["inspect"][m],
                    k["family"],
                )
                for h in sign[m]
            ]
        )
    out = {
        key: np.array([[row[key] for row in model] for model in rows]).swapaxes(1, 2)
        for key in rows[0][0]
    }
    np.testing.assert_allclose(out["mean"], y["diff"][..., 0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(out["leave"].mean(-1), out["mean"], atol=1e-12, rtol=0)
    return {
        "run": 6511,
        "registration": p.REG,
        "sources": [
            PINS[i] for i in (6441, 6462, 6466, 6469, 6470, 6498, 6504, 6509, 6510)
        ],
        "pairs": run.COMPS,
        "layout": "Model, score contrast, seed, population. Leave one of 24 wording pairs out, two tickets per pair. Delete-one jackknife standard error over 512 draw blocks with recalibrated constant budgets. No population inference over new language.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
