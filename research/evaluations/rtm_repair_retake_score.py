"""R7268. Utility and required model passes of restoring trust after an edit."""

import numpy as np
import rtm_repair_retake_policy as p
import rtm_repair_softread_score as old

io, PINS = p.io, p.PINS
LOCK = "7ca1d254efff027b364032dc73b67bbaaf0b287733f23324b1da001810b36e1c"
COMMIT = "654f062b41f90e2290279755eb396bbbd45a335c"
DEST = p.file(7268, "score")
GAPS = (
    "off",
    "hardRelation",
    "hardFusion",
    "softFusion",
    "unchanged",
    "uncertain",
    "hardDirect",
    "softDirect",
    "meanDirect",
    "matched",
)


def evaluate(group, prior, rates):
    if (
        group.shape != (24, 2, 84)
        or prior.shape != (24, 2, 310)
        or rates.shape != (3, 3)
        or not all(
            ((x >= -1e-12) & (x <= 1 + 1e-12)).all() for x in (group, prior, rates)
        )
    ):
        raise ValueError("Invalid aggregate inputs")

    def subsets(x):
        y = x.sum(0)
        return np.concatenate([y[None] / 24, (y - x) / 23])

    a, b = subsets(group), subsets(prior)
    base = np.concatenate(
        (
            b[..., [168, 167, 4, 0]],
            a[..., 1:3],
            *(
                x.max(-1, keepdims=True)
                for x in (b[..., 169:], b[..., 5:86], b[..., 86:167], a[..., 3:])
            ),
        ),
        -1,
    )
    delta = a[..., 0, None] - base
    accepted = (delta[0] >= np.array([0.03] + [0.01] * 9) - 1e-12) & (
        delta[1:].min(0) > 1e-12
    )
    return {
        "group": group,
        "delta": delta,
        "rates": rates,
        "passes": 2 + 6 * rates,
        "accepted": accepted,
        "both": np.array(accepted.all()),
    }


def inputs():
    if PINS[7267] != LOCK:
        raise ValueError("Changed action lock")
    indices, _, mass = old.inputs()
    return indices, io.load(p.DEST, LOCK), io.load(old.DEST, PINS[7265])["group"], mass


def report():
    indices, f, prior, mass = inputs()
    w = p.dev.probabilities(mass).ravel()
    rates = np.stack([w @ a.reshape(len(w), 16, 3).mean(1) for a in f["actions"]])
    groups = []
    for i, v in zip(indices, f["votes"], strict=True):
        x = np.stack([(w @ m.reshape(len(w), -1)).reshape(128, 84) for m in v])
        hits = 0.5 + x * (0.5 - i[:, 2:3])
        groups.append(np.stack([hits[:, i[:, 0] == j].mean(1) for j in range(8)]))
    return {
        "run": 7268,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[n] for n in (7160, *p.soft.PANELS, 7264, 7265, 7267)],
        "gaps": GAPS,
        "layout": "Primary inspection mixture. Rates and forward rows per panel and rule. Each retained pair uses two display orders. Direct controls can reuse neutral outputs.",
    }, evaluate(np.concatenate(groups), prior, rates)


if __name__ == "__main__":
    io.save(DEST, *report())
