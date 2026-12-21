"""R7295. Aggregate once, fitting each direct gain outside the held panel."""

import numpy as np
import rtm_repair_fiveway_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7295, "score")
LOCK = "cde35417bdab0d720cd2f07505759e043753971602456f471baa650c5b198bec"
COMMIT = "89f789f260cfc014386ffef8d2ba4d9adf2681e8"


def summarize(group):
    if (
        group.shape != (3, 5, 8, 2, 6)
        or not ((group >= -1e-12) & (group <= 1 + 1e-12)).all()
    ):
        raise ValueError("Invalid aggregate")
    comparison = group[..., 2, None] - group[..., [0, 1, 3, 4, 5]]
    win = np.stack(
        [
            (comparison > 1e-12).sum((1, 2)),
            (abs(comparison) <= 1e-12).sum((1, 2)),
            (comparison < -1e-12).sum((1, 2)),
        ],
        -1,
    )
    delta = comparison.mean((1, 2))
    omit = np.stack([comparison[:, np.arange(5) != i].mean((1, 2)) for i in range(5)])
    robust = (delta >= np.array([0.03, 0.01, 0.01, 0.01, 0.01]) - 1e-12) & (
        omit.min(0) > 1e-12
    )
    return {
        "delta": delta,
        "win": win,
        "omit": omit,
        "robust": robust,
        "inspectionGain": group[2, ..., 2].mean((0, 1)) - group[1, ..., 2].mean((0, 1)),
    }


def integrate(index, f, mass):
    weights = p.base.dev.probabilities(mass).ravel()
    m = np.arange(4)[None, :, None, None, None, None]
    stats = []
    panels = []
    for idx, z, state, calls in zip(
        index, f["raw"], f["state"], f["calls"], strict=True
    ):

        def rate(x):
            return weights @ x.reshape(-1, 16).mean(1)

        stats.append([rate(state == 0), rate(state != m), 32 + 16 * rate(calls)])
        slot = 2 * idx[:, 0] + idx[:, 1]
        sign = 0.5 - idx[:, 2]
        prob = np.stack([weights @ (state == i).reshape(-1, 16) for i in range(4)])
        orientation = np.stack(
            [
                np.broadcast_to(np.array([1, 0, 0, 0])[:, None], prob.shape),
                np.broadcast_to(np.array([0.7, 0.1, 0.1, 0.1])[:, None], prob.shape),
                prob,
            ]
        )
        credit = 0.5 + np.einsum("cat,matv,t->ctmv", orientation[..., slot], z, sign)
        panels.append(
            np.stack([credit[:, idx[:, 0] == g].mean(1) for g in range(8)], 1)
        )
    all_scores = np.stack(panels, 1)
    grid = all_scores[..., 4:].mean(2)
    train = (grid.sum(1, keepdims=True) - grid) / 4
    chosen = (train >= train.max(-1, keepdims=True) - 1e-12).argmax(-1)
    selected = np.take_along_axis(all_scores[..., 4:], chosen[:, :, None, :, None], -1)
    group = np.concatenate([all_scores[..., [0, 1, 2, 33, 3]], selected], axis=-1)
    return {
        "group": group,
        "stats": np.array(stats),
        "chosen": chosen,
        **summarize(group),
    }


def inputs():
    if LOCK != PINS[7294]:
        raise ValueError("Changed panel votes")
    return (
        np.stack([x["index"] for x in p.load_data()]),
        io.load(p.DEST, LOCK),
        io.load(p.prior.old.cal.file(7160, "score"), PINS[7160])["mass"][1],
    )


def report():
    return {
        "run": 7295,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7186, 7201, 7225, 7270, 7285, 7294)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Clean, current uninspected, after inspections. Within each panel and group compare off, relation, joint, fixed, standalone, held-panel direct. Win, tie, loss by operation. Stats are repaired success, edit probability, calls.",
    }, integrate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
