"""R6302. Label-free advantage bound for actual history-dependent actions."""

import numpy as np
import rtm_repair_center_score as center
import rtm_repair_scope_policy as policy

io = policy.io
PINS = policy.PINS
DEST = policy.data.file(6302, "limit")
REGISTER = "19e92cebee57a058af182de995341a02d402644c"
DIRECT = (6, 4, 7)


def bound(inside, outside, links, law):
    """Any truth assignment may choose a sign per ticket but not per history."""
    if (
        inside.shape != outside.shape
        or inside.shape[-2:] != (4, 64)
        or not (np.isin(inside, (0, 1)).all() and np.isin(outside, (0, 1)).all())
    ):
        raise ValueError("Expected matched binary actions")
    if (
        links.shape != (4, 2)
        or len(np.unique(links, axis=0)) != 4
        or not np.isin(links, (0, 1)).all()
    ):
        raise ValueError("Linkages")
    if (
        law.shape != (3, 64, 2)
        or not np.isfinite(law).all()
        or (law < 0).any()
        or not np.allclose(law.sum((1, 2)), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("World probabilities")
    q = law.mean(0)
    # Action 0 minus action 1 payoff for topic 0 with each possible source.
    # Winner index 0 uses the aggregate column and 1 uses the episode.
    sign = 1.0 - 2.0 * links[:, ::-1]
    advantage = 0.375 * (sign @ q.T)
    change = outside.astype(float) - inside
    zero = (change * advantage).sum((-1, -2)) / 4
    disagree = (np.abs(change) * q.sum(-1)).sum((-1, -2)) / 4
    return {
        "zero": zero,
        "disagree": disagree,
        "loose": 0.375 * disagree.mean(-1),
        "ceiling": np.abs(zero).mean(-1),
    }


def report():
    p = io.load(policy.DEST, PINS[6298])
    z = io.load(center.DEST, PINS[6290])
    actions = p["choice"]
    out = bound(actions[:, :, :3], actions[:, :, DIRECT], z["cases"], z["law"])
    if (out["ceiling"] > out["loose"] + 1e-12).any():
        raise ValueError("Impossible advantage")
    return {
        "run": 6302,
        "registration": REGISTER,
        "sources": [PINS[6290], PINS[6298]],
        "arms": policy.ARMS[:3],
        "comparisons": [policy.ARMS[i] for i in DIRECT],
        "layout": "Model, seed, internal arm. Zero and disagree additionally retain the ticket axis. Zero is the signed payoff gap if topic 0 is true. Only actions and existing world probabilities enter the calculation.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
