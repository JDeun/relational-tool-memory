"""R7106. Measure selective gains, mistakes and room for improvement."""

import numpy as np
import rtm_repair_tiehelp_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(7106, "score")
COMMIT = "27c57d41233bfab6eb46a65149e763378145c9e3"
LOCK = "0d0cd96b70146b8019424a1af19de101d7422f0f0fbd73d25eba03d7d4578aca"


def evaluate(prefix, policy, index):
    choice = policy[prefix + "Choice"]
    gate = policy[prefix + "Gate"]
    passed = policy[prefix + "Passed"]
    n = len(index)
    if (
        choice.shape != (2, 2, len(src.NAMES[prefix]), n)
        or gate.shape != (2, n)
        or not np.isin(choice, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid panel")
    truth = 1 - 2 * index[:, 2]
    hit = 0.5 + 0.5 * choice * truth
    other = [i for i in range(choice.shape[2]) if i not in (1, 3)]

    def gap(rows):
        avg = hit[..., rows].mean(-1)
        return avg[..., 1:2] - np.stack(
            [avg[..., 0], avg[..., 2], avg[..., other].max(-1)], axis=2
        )

    delta = gap(np.ones(n, bool))
    leave = np.stack([gap(index[:, 0] != g) for g in range(8)])
    accepted = passed[None, :, None] & (delta >= 0.01 - 1e-12) & (leave.min(0) > 1e-12)
    lifted = hit[:, :, 1] - hit[:, :, 0]
    stats = np.stack(
        [
            (lifted > 0).sum(-1),
            (lifted < 0).sum(-1),
            np.maximum(lifted, 0).sum(-1),
            np.maximum(-lifted, 0).sum(-1),
        ],
        -1,
    )
    if not np.allclose(
        stats[..., 2] - stats[..., 3], delta[..., 0] * n, atol=1e-12, rtol=0
    ):
        raise ValueError("Inconsistent gain")
    ceiling = ((1 - hit[:, :, 0]) * gate[:, None, :]).mean(-1)
    counts = gate.sum(-1)
    conditional = np.divide(
        (hit * gate[:, None, None, :]).sum(-1),
        counts[:, None, None],
        out=np.zeros(hit.shape[:-1]),
        where=counts[:, None, None] > 0,
    )
    result = {
        "Hit": hit,
        "Delta": delta,
        "Leave": leave,
        "Accepted": accepted,
        "Handoff": counts,
        "Transitions": stats,
        "Ceiling": ceiling,
        "Conditional": conditional,
        "Rate": hit.mean(-1),
    }
    return {prefix + k: v for k, v in result.items()}


def report():
    if PINS[7105] != LOCK:
        raise ValueError("Changed gate decisions")
    policy = io.load(src.DEST, LOCK)
    new = evaluate("new", policy, io.load(src.new.DEST, PINS[7096])["index"])
    old = evaluate("old", policy, io.load(src.old.DEST, PINS[7081])["index"])
    both = (new["newAccepted"] & old["oldAccepted"]).all(1)
    return {
        "run": 7106,
        "registration": src.REG,
        "sources": [PINS[i] for i in (7081, 7096, 7105)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Two gates, two models and the readers in R7105. Contrasts against unchanged text vote, disabled model and strongest direct fallback. Transitions count improved and harmed tickets and sum positive and negative credits. Ceiling is the maximum possible gain from perfect routing on handed-off requests.",
    }, {**new, **old, "both": both}


if __name__ == "__main__":
    io.save(DEST, *report())
