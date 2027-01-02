"""R7265. Score four-state predictions on three existing panels."""

import numpy as np
import rtm_repair_softread_policy as p

io, PINS = p.io, p.PINS
LOCK = "381d3df9c21d314065f71a3746f846f3e3e8a1ddb7a92906d18fe258fc34daca"
COMMIT = "2be1184a52de9d5bff19a84ee60f31fbeaa77ba4"
DEST = p.file(7265, "score")
GAPS = (
    "off",
    "hardRelation",
    "hardFusion",
    "collapsed",
    "softRelation",
    "hardDirect141",
    "softDirect81",
    "meanDirect81",
)


def summarize(group):
    if (
        group.shape != (24, 2, 310)
        or not ((group >= -1e-12) & (group <= 1 + 1e-12)).all()
    ):
        raise ValueError("Invalid operation scores")
    full = group.sum(0)
    mean = np.concatenate([full[None] / 24, (full - group) / 23])
    baseline = np.concatenate(
        [
            mean[..., [168, 167, 4, 3, 1]],
            *(
                mean[..., s].max(-1, keepdims=True)
                for s in (slice(169, None), slice(5, 86), slice(86, 167))
            ),
        ],
        -1,
    )
    delta = mean[..., 0, None] - baseline
    accepted = (delta[0] >= np.array([0.03] + [0.01] * 7) - 1e-12) & (
        delta[1:].min(0) > 1e-12
    )
    return {
        "group": group,
        "mean": mean[0],
        "delta": delta,
        "accepted": accepted,
        "both": np.array(accepted.all()),
    }


def score(index, votes, mass):
    if (
        votes.shape != (2, 17, 4, 2, 2, 2, 128, 310)
        or index.shape != (128, 3)
        or not np.isin(index[:, 2], (0, 1)).all()
    ):
        raise ValueError("Invalid panel")
    w = p.dev.probabilities(mass).reshape(-1)
    group = index[:, 0][None, :] == np.arange(8)[:, None]
    if not (group.sum(1) == 16).all():
        raise ValueError("Unbalanced operations")
    result = []
    for v in votes:
        avg = (w @ v.reshape(len(w), -1)).reshape(128, 310)
        hit = 0.5 + (0.5 - index[:, 2:3]) * avg
        result.append(group @ hit / 16)
    return np.stack(result, 1)


def inputs():
    if LOCK != PINS[7264]:
        raise ValueError("Changed prediction lock")
    fixed = io.load(p.DEST, LOCK)
    indices = [
        io.load(src.DEST, PINS[n])["index"]
        for src, n in zip(
            (p.dev.first.src.panel.src, p.dev.second.src.panel.src, p.last.src),
            p.PANELS,
            strict=True,
        )
    ]
    return indices, fixed, io.load(p.dev.cal.file(7160, "score"), PINS[7160])["mass"][1]


def report():
    indices, f, mass = inputs()
    group = np.concatenate(
        [score(i, v, mass) for i, v in zip(indices, f["votes"], strict=True)]
    )
    return {
        "run": 7265,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[n] for n in (7160, *p.PANELS, 7264)],
        "gaps": GAPS,
        "layout": "Panel order R7186, R7201, R7225. Equal operation weights, primary selective inspection mixture, re-optimize each direct grid on each omission.",
    }, summarize(group)


if __name__ == "__main__":
    io.save(DEST, *report())
