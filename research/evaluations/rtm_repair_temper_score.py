"""R6478. Apply the held-out decision and action-preservation criteria."""

import numpy as np
import rtm_repair_routing_score as core
import rtm_repair_temper_policy as policy

io = policy.io
PINS = policy.PINS
DEST = policy.scale.file(6478, "score")
FREEZE = "6310016972acf38fecdcfd1baf9c25edb09662a0"


def gates(rate, old, agree_changes):
    delta = rate[:, :, 0] - old["rate"][:, :, 0]
    best = old["baseline"].copy()
    best[..., 1] = np.maximum(best[..., 1], rate[:, :, 3:6].max(2))
    margin = rate[:, :, 0, :, None] - best
    gate = margin >= np.array([0.03, 0.01, 0.01]) - 1e-12
    both = rate[:, :, 0] - rate[:, :, 6:8].max(2)
    change = (delta >= 0.001 - 1e-12) & (agree_changes == 0)
    return {
        "delta": delta,
        "best": best,
        "margin": margin,
        "unique": gate,
        "pooledGap": both,
        "check": change,
        "adopt": np.array([change.all(), gate.all(), (both > 1e-12).all()]),
    }


def inputs():
    _, z, p, c = core.inputs()
    prior = io.load(core.DEST, PINS[6470])
    x = io.load(policy.DEST, PINS[6477])
    parts = io.load(core.sample.source.previous.score.channel.DEST, PINS[6412])["part"][
        z["eval"]
    ].sum(-1)
    agree = parts[..., 0] * parts[..., 1] < 0
    choice = x["choice"].reshape(*x["choice"].shape[:-1], 2, 512, 4)
    return prior, p, choice, c, agree


def report():
    prior, p, choice, c, agree = inputs()
    rate, _, draw = core.scores(choice, prior["topic"], c)
    changes = ((choice[:, :, 0] != p[:, :, 0]) & agree).sum((-1, -2, -4))
    gap = draw[:, :, 0] - prior["draws"][:, :, 0]
    se = gap.std(-1, ddof=1) / np.sqrt(gap.shape[-1])
    return {
        "run": 6478,
        "registration": policy.scale.REG,
        "freeze": FREEZE,
        "sources": [PINS[k] for k in (6412, 6441, 6462, 6466, 6469, 6470, 6477)],
        "layout": "Rates by model, seed, reader, group. Primary minus untempered, SE from 512 draws. Unique benchmark includes new direct readers. Pooled gap uses both 2-read fixed policies. Adopt flags: primary, unique, positive gap versus pooled.",
    }, {"rate": rate, "changes": changes, "se": se, **gates(rate, prior, changes)}


if __name__ == "__main__":
    io.save(DEST, *report())
