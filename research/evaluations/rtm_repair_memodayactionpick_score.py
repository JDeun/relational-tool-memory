"""R9258. Score the ninth observation against equal-budget probes by whole rules."""

import numpy as np
import rtm_repair_memodayactionpick_data as d


def count(pred, target, raw):
    # Wrong source choice swaps the two predictions relative to the truth.
    right = (pred == target).sum((1, 3)).T
    wrong = (pred[:, ::-1] == target).sum((1, 3)).T
    change = raw["change"]
    by = np.empty((64, 4, 32, 7, 4), np.int64)
    for j in range(7):
        own = j + 1 if j < 6 else 0
        for k, chosen in enumerate(
            (0, raw["early"], raw["decision"][..., 0, :], raw["decision"][..., own, :])
        ):
            nbad = np.count_nonzero(change != chosen, axis=2)
            by[:, :, :, j, k] = (64 - nbad) * right[:, j] + nbad * wrong[:, j]
    return by


def contrast(t):
    change = t[..., :6, 3] - t[..., :6, 2]
    other = t[..., 0, 3, None] - np.concatenate(
        (t[..., 0, :2], t[..., [6, 1, 2, 3, 4, 5], 3]), axis=-1
    )
    return np.concatenate((change, other), axis=-1)


def aggregate(by, weight):
    if (
        weight.shape != (64, 32)
        or not (weight.sum(1) == 64).all()
        or not np.all(weight > 0)
    ):
        raise ValueError("Expected 64 units of demand per history")
    count = by[:, :3].sum(1)
    w = weight[..., None, None]
    primary = (count * w).sum((0, 1)) * 32 / (3 * 64 * w.sum())
    exceptions = (by[:, 3] * w).sum((0, 1)) * 32 / (64 * w.sum())
    rng = np.random.default_rng(925801)

    def draws(n):
        return np.stack(
            [np.bincount(r, minlength=n) for r in rng.integers(n, size=(4096, n))]
        ).astype(float)

    histories = draws(64)
    rules = draws(32)
    mass = ((histories @ weight) * rules).sum(1)
    delta = contrast(count)
    gain = np.stack(
        [
            ((histories @ (weight * x)) * rules).sum(1) * 32 / (3 * 64 * mass)
            for x in np.moveaxis(delta, -1, 0)
        ],
        axis=-1,
    )
    ci = np.quantile(gain, [0.025, 0.975], axis=0).T
    return {
        "primary": primary,
        "exceptions": exceptions,
        "effect": contrast(primary),
        "ci": ci,
    }


def assess(summary, wall):
    effect, low, ex = summary["effect"], summary["ci"][:, 0], summary["exceptions"]
    adopt = (
        effect[0] >= 1
        and low[0] > 0
        and ex[0, 3] - ex[0, 2] >= -1
        and 10 * int(wall[:, 1].sum()) <= 11 * int(wall[:, 0].sum())
    )
    candidate = (
        adopt
        and effect[8] >= 24
        and low[8] > 0
        and (effect[10:] >= 8).all()
        and (low[10:] > 0).all()
    )
    return {"adopt": np.asarray(adopt), "candidate": np.asarray(candidate)}


def grade(public, policy, labels, raw):
    pred = policy["pred"][0, list(d.READERS)].reshape(7, 2, 32, 8)
    target = np.where(
        policy["direction"][0, ..., None] > 0, labels[..., 0], labels[..., 1]
    ).reshape(2, 32, 8)
    by = count(pred, target, raw)
    summary = aggregate(by, public["weight"])
    wall = raw["wall"][:, :3].reshape(-1, 7)
    return {
        "by": by,
        **summary,
        **assess(summary, wall),
        "wallUs": wall.mean(0) / 1000,
        "cpuUs": raw["cpu"][:, :3].reshape(-1, 7).mean(0) / 1000,
        "p95Us": np.quantile(wall, 0.95, axis=0) / 1000,
        "buildUs": raw["build"].mean(0) / 1000,
    }


def report():
    return {
        "run": 9258,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9251, 9253, 9256, 9257)],
        "readers": d.ARMS,
        "modes": ("prior", "early", "demand", "own"),
        "seed": 925801,
        "layout": "Weighted correct actions per 512. First six contrasts compare own with demand; then contrast reader with its prior and early, disabled, original, four direct paths. Timings use primary worlds, demand followed by six sensitive policies.",
    }, grade(d.read(9256), d.center.read(9253), d.center.pairing()[1], d.read(9257))


if __name__ == "__main__":
    d.io.save(d.file(9258, "score"), *report())
