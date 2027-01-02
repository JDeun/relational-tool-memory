"""R8090. Score the frozen two-model service decisions, clustered by provider."""

import numpy as np
import rtm_repair_memotopic_data as p
import rtm_repair_memotopic_direct as direct

io, PINS = p.io, p.PINS
LOCK = "819381bf36e8643a694fe9e7e5c322fed007d1f4c1018b40cfdd79957fedcfea"
COMMIT = "aa75d3ae86d25c85091fb3b630f44fec24d68e52"
DEST = p.file(8090, "score")


def differences(rate):
    slot = rate[..., 0]
    return np.stack((slot - rate[..., 2], slot - rate[..., 8:].max(-1)), -1)


def evaluate(d, y):
    actions = np.concatenate((y["pred"], y["direct"]), axis=2)
    if (
        actions.shape != (2, 256, 17, 2)
        or actions.dtype.kind not in "iu"
        or not np.isin(actions[..., 0], (0, 1)).all()
        or not np.isin(actions[..., 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Expected both lanes and quantities from 1 to 8")
    correct = (actions == d["target"][None, 256:, None, :]).all(-1)
    approved = d["allowed"][256:][
        np.arange(256)[None, :, None], actions[..., 0], actions[..., 1] - 1
    ]
    if (correct & ~approved).any():
        raise ValueError("Unapproved optimum")
    grid = correct.reshape(2, 32, 2, 4, 17)
    clear = grid[:, :, 0].mean((1, 2))
    complete = grid[:, :, 1].all(2)
    rate = complete.mean(1)
    by_language = complete.reshape(2, 2, 16, 17).mean(2)
    flip = (
        (actions[:, :, 0] != actions[:, :, 6]).any(-1).reshape(2, 32, 2, 4).sum((1, 3))
    )
    restored = (actions[:, :, 0] == actions[:, :, 7]).all((1, 2))
    indices = np.random.default_rng(808602).integers(32, size=(4096, 32))
    boot = complete[:, indices].mean(2)
    interval = np.quantile(differences(boot), [0.025, 0.975], axis=1).transpose(1, 2, 0)
    delta = differences(rate)
    margins = rate[:, :1] - rate
    passed = (
        (rate[:, 0] >= 0.75)
        & (margins[:, [1, 5]] >= 0.10).all(1)
        & (clear[:, 0] >= 0.95)
        & (clear[:, 0] - clear[:, 1] >= -0.01)
        & restored
    )
    both = passed & (margins[:, [3, 4]] >= 0.02).all(1)
    internal = both & (delta >= 0.05).all(1) & (interval[..., 0] > 0).all(1)
    return {
        "correct": correct,
        "approved": approved,
        "accuracy": correct.mean(1),
        "approval": approved.mean(1),
        "clear": clear,
        "complete": complete,
        "rate": rate,
        "byLanguage": by_language,
        "flip": flip,
        "restored": restored,
        "delta": delta,
        "interval": interval,
        "pass": passed,
        "both": both,
        "internal": internal,
    }


def report():
    if PINS[8089] != LOCK:
        raise ValueError("Predictions changed since registration")
    d = io.load(p.DEST, PINS[8086])
    y = io.load(p.file(8089, "policy"), LOCK)
    return {
        "run": 8090,
        "registration": p.REG,
        "sources": [PINS[8086], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.ARMS + direct.NAMES,
        "layout": "Two models and seventeen arms. A provider wins only with perfect performance under two ambiguous queries and both record orders. Paired resampling chooses the strongest direct policy on every draw.",
    }, evaluate(d, y)


if __name__ == "__main__":
    io.save(DEST, *report())
