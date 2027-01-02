"""R9243. Count decisions by rule before resampling histories and rules."""

import numpy as np
import rtm_repair_memodaygatecross_policy as m


def evaluate(base, p, truth, change):
    if (
        base.shape != (4, 2, 32, 8)
        or truth.shape != (2, 32, 8)
        or p.shape != (64, 4, 64, 5, 32)
        or change.shape != (64, 4, 64, 32)
    ):
        raise ValueError("Unaligned maps or source scores")
    by = np.empty((64, 4, 32, 4, 5), dtype=np.int64)
    for i in range(64):
        for r in range(4):
            labels = np.where(
                change[i, r, :, None, :, None].astype(bool), truth[::-1], truth
            )
            prob = p[i, r].transpose(1, 0, 2)[:, :, None, :, None]
            for arm, original in enumerate(base):
                y = (1 - prob) * original + prob * original[::-1]
                by[i, r, :, arm, :] = ((y > 0) == labels).sum((1, 2, 4)).T
    return by


def contrast(t):
    prior, hard8, soft8, hard9, soft9 = np.moveaxis(t[..., 0, :], -1, 0)
    return np.stack(
        [
            soft8 - hard8,
            soft9 - hard9,
            soft8 - t[..., 2, 2],
            soft8 - t[..., 3, 2],
            hard8 - prior,
            soft9 - soft8,
            soft8 - t[..., 1, 2],
        ],
        axis=-1,
    )


def grade(by, weight):
    if (
        by.shape != (64, 4, 32, 4, 5)
        or weight.shape != (64, 32)
        or not (weight.sum(1) == 64).all()
        or not (weight > 0).all()
    ):
        raise ValueError("Invalid demand or unpaired histories")
    weight = weight.astype(float)
    # Keep the three regimes together for a given policy and history.
    counts = by[:, :3].sum(1)
    w = weight[:, :, None, None]
    primary = (w * counts).sum((0, 1)) * 32 / (3 * 64 * weight.sum())
    exceptions = (w * by[:, 3]).sum((0, 1)) * 32 / (64 * weight.sum())
    delta = contrast(counts)
    effect = contrast(primary)
    rng = np.random.default_rng(924301)

    def draws(n):
        rows = rng.integers(n, size=(4096, n))
        return np.stack([np.bincount(row, minlength=n) for row in rows]).astype(float)

    histories = draws(64)

    def interval(policies):
        mass = ((histories @ weight) * policies).sum(1)
        samples = np.stack(
            [
                ((histories @ (weight * d)) * policies).sum(1) * 32 / (3 * 64 * mass)
                for d in np.moveaxis(delta, -1, 0)
            ],
            axis=-1,
        )
        return np.quantile(samples, [0.025, 0.975], axis=0).T

    hist = interval(1)
    cross = interval(draws(32))
    signal = (effect[:2] >= 1) & (hist[:2, 0] > 0) & (cross[:2, 0] > 0)
    candidate = signal[0] and (effect[2:4] >= 8).all() and (cross[2:4, 0] > 0).all()
    return {
        "by": by,
        "primary": primary,
        "exceptions": exceptions,
        "effect": effect,
        "historyCI": hist,
        "crossCI": cross,
        "signal": signal,
        "candidate": np.asarray(candidate),
    }


def report():
    ref = m.only.read(9239)
    labels = m.only.pairing()[1]
    target = np.where(
        ref["direction"][0, ..., None] > 0, labels[..., 0], labels[..., 1]
    ).reshape(2, 32, 8)
    policy = m.read(9242)
    trace = m.soft.cap.read(9214)
    by = evaluate(policy["base"], policy["p"], target, trace["change"])
    return {
        "run": 9243,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9214, 9237, 9239, 9242)],
        "seed": 924301,
        "arms": m.ARMS,
        "modes": m.soft.MODES,
        "layout": "Unweighted hits over 64 maps by history, regime, policy, reader and choice. Weighted primary and exception hits per 512. Contrasts are soft gains at eight and nine, soft8 vs concat and post, hard8 vs prior, soft9 vs soft8, soft8 vs disabled.",
    }, grade(by, trace["weight"])


if __name__ == "__main__":
    m.io.save(m.file(9243, "score"), *report())
