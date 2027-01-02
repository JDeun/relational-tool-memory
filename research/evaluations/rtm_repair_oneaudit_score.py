"""R7115. One-call policies across hidden record quality distributions."""

import numpy as np
import rtm_repair_oneaudit_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7115, "score")
LOCK = "c6f24bfebaa924f28bfd47317b99759ca28d284c39cb3e20f0a98ef35a9b6179"
COMMIT = "ae16d359bfd896b9b62cfc62f20bb32ec286152e"
GAPS = ("none", "alwaysLive", "bestHistorical", "bestTextAnyPolicy")


def evaluate(choice, index, mix, passed):
    if (
        choice.shape != (2, 4, 2, 6, 13, 128)
        or index.shape != (128, 3)
        or mix.shape != (5, 4)
        or not np.isin(choice, [-1, 0, 1]).all()
        or (mix < 0).any()
        or (mix.sum(1) != 100).any()
        or not np.array_equal(choice[0, :, :, :, 1:], choice[1, :, :, :, 1:])
    ):
        raise ValueError("Unpaired policies or invalid mixture")
    truth = 1 - 2 * index[:, 2]
    # Two checked variants, one point for a tie and two for a correct answer.
    twice = (1 + truth * choice).sum(2)
    total = np.einsum("sw,mwprn->smprn", mix, twice, dtype=np.int64)

    def compare(keep):
        counts = total[..., keep].sum(-1)
        primary = counts[:, :, 5, 0]
        bench = np.stack(
            [
                counts[:, :, 0, 0],
                counts[:, :, 1, 0],
                counts[:, :, 2:5, 0].max(-1),
                counts[:, :, :, 1:].max((-1, -2)),
            ],
            -1,
        )
        return (primary[..., None] - bench) / (400 * keep.sum())

    delta = compare(np.ones(128, bool))
    leave = np.stack([compare(index[:, 0] != k) for k in range(8)])
    accepted = (delta[0] >= 0.01 - 1e-12) & (leave[:, 0].min(0) > 0) & passed[:, None]
    return {
        "world": twice.sum(-1) / 512,
        "mean": total.sum(-1) / 51200,
        "byGroup": np.stack(
            [total[..., index[:, 0] == k].sum(-1) / 6400 for k in range(8)]
        ),
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "both": accepted.all(0),
    }


def report():
    if PINS[7114] != LOCK:
        raise ValueError("Changed choices")
    data = io.load(p.prev.src.DEST, PINS[7108])
    fixed = io.load(p.DEST, LOCK)
    return {
        "run": 7115,
        "registration": p.REG,
        "sources": [PINS[7108], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "gaps": GAPS,
        "methods": p.POLICIES,
        "readers": p.READERS,
        "layout": "World rates by model, world, policy, reader. Mean by mixture, model, policy and reader. Group and omission axes first. Every contrast uses the adaptive two-site reader as the candidate. Acceptance on the primary mixture only.",
    }, evaluate(fixed["decision"], data["index"], fixed["mix"], fixed["passed"])


if __name__ == "__main__":
    io.save(DEST, *report())
