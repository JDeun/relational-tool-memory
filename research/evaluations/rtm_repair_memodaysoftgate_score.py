"""R9232. Compare source weighting and hard selection with the same observations."""

import numpy as np
import rtm_repair_memodaysoftgate_data as d


def evaluate(base, p, truth, change, weights):
    # Reuse only source-choice probabilities. Targets are fixed by actual changes.
    if (
        base.shape != (4, 2, 32, 8)
        or truth.shape != (2, 32, 8)
        or p.shape != (64, 4, 64, 5, 32)
        or change.shape != (64, 4, 64, 32)
        or weights.shape != (64, 32)
        or not (weights.sum(1) == 64).all()
    ):
        raise ValueError("Unaligned maps, scores or demand")
    results = np.empty((64, 4, 4, 5, 2))
    # For each policy, summarize the 64 possible maps within one regime.
    for i in range(64):
        weight = weights[i] / 2
        for r in range(4):
            labels = np.where(
                change[i, r, :, None, :, None].astype(bool), truth[::-1], truth
            )
            prob = p[i, r].transpose(1, 0, 2)[:, :, None, :, None]
            for arm in range(4):
                original = base[arm]
                y = (1 - prob) * original + prob * original[::-1]
                hits = ((y > 0) == labels).sum(axis=(1, 2, 4)) @ weight / 64
                err = (
                    np.square(np.clip((y + 1) * 0.5, 0, 1) - labels).sum(axis=(1, 2, 4))
                    @ weight
                    / (64 * 512)
                )
                results[i, r, arm, :, 0] = hits
                results[i, r, arm, :, 1] = err
    return results


def contrast(t):
    diff9 = t[..., 4, :] - t[..., 3, :]
    diff8 = t[..., 2, :] - t[..., 1, :]
    effect = np.concatenate((diff9, diff8), axis=-1) * [1, -1, 1, -1]
    return effect, t[..., 0, 4, 0, None] - t[..., 1:, 4, 0]


def grade(results):
    main = results[:, :3].mean(1)
    primary = main.mean(0)
    effect, adv = contrast(primary)
    draws = np.random.default_rng(923201).integers(64, size=(4096, 64))
    samples = contrast(np.stack([main[g].mean(0) for g in draws]))
    ci, adv_ci = (
        np.moveaxis(np.quantile(x, [0.025, 0.975], axis=0), 0, -1) for x in samples
    )
    adopt = effect[0, 0] >= 1 and ci[0, 0, 0] > 0 and effect[0, 1] >= 0
    calibration = effect[0, 1] >= 0.001 and ci[0, 1, 0] > 0 and effect[0, 0] >= -0.5
    candidate = adopt and (adv >= 8).all() and (adv_ci[:, 0] > 0).all()
    return {
        "primary": primary,
        "exceptions": results[:, 3].mean(0),
        "effect": effect,
        "advantage": adv,
        "ci": ci,
        "advCI": adv_ci,
        "adopt": np.asarray(adopt),
        "calibration": np.asarray(calibration),
        "candidate": np.asarray(candidate),
    }


def report():
    ref = d.gate.read(9227)
    labels = d.gate.pairing()[1]
    target = np.where(
        ref["direction"][0, ..., None] > 0, labels[..., 0], labels[..., 1]
    ).reshape(2, 32, 8)
    policy = d.read(9231)
    trace = d.cap.read(9214)
    values = evaluate(
        policy["base"], policy["p"], target, trace["change"], trace["weight"]
    )
    return {
        "run": 9232,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9214, 9223, 9227, 9231)],
        "seed": 923201,
        "arms": d.ARMS,
        "modes": d.MODES,
        "layout": "Weighted hits per 512, per-decision mean squared error. Effects positive for hit gains and error reductions at 9 then 8. History-level resampling conditional on fixed text.",
    }, grade(values)


if __name__ == "__main__":
    d.io.save(d.file(9232, "score"), *report())
