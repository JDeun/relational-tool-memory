"""R9466. Evaluate attenuation under the fixed 3:1 prior on persistence vs reversal."""

import numpy as np
import rtm_repair_memodaycopyprior_data as m
from rtm_repair_memodaycopyprior_kernel import classify, components


def benchmark(bank, raw):
    # Oracle knows present copy probability, not the twin or the hidden direction.
    out = np.empty((len(bank["old"]), 5, 2, 32))
    for i, j, k in np.ndindex(out.shape[:-1]):
        group = classify(
            bank["old"][i], *(raw[key][i, j, k, 1] for key in ("site", "copy", "reply"))
        )
        a, b = components(
            tuple(np.bincount(group, minlength=6)), float(bank["rho"][i, j])
        )
        out[i, j, k] = a[group] / b
    out[np.abs(out - 0.5) < 1e-14] = 0.5
    return out


def evaluate(bank, raw):
    oracle = benchmark(bank, raw)
    p = np.concatenate([raw["prob"][:, :, :, 1], oracle[..., None, :]], axis=-2)
    flip = (bank["truth"] != bank["old"][:, None, :])[:, None, :, None, :]
    loss = np.square(p - flip).mean((-1, 2))
    correct = ((p > 0.5) == flip).sum(-1).mean(2)

    def aggregate(arr):
        return 0.75 * arr[:, 0] + 0.25 * arr[:, 1]

    main = aggregate(loss)
    diff = main - main[:, 4:5]
    acc = aggregate(correct)
    rng = np.random.default_rng(946601)
    counts = np.stack(
        [
            np.bincount(row, minlength=len(p))
            for row in rng.integers(len(p), size=(4096, len(p)))
        ]
    )
    bounds = np.quantile(counts @ diff / len(p), [0.025, 0.975], axis=0).T
    pass_arm = (
        (diff.mean(0) >= 0.0001)
        & (bounds[:, 0] > 0)
        & (acc.mean(0) <= acc[:, 4].mean() + 0.1)
    )
    restored = all(
        np.array_equal(raw[k][:, :, :, :2], raw[k][:, :, :, 2:])
        for k in ("prob", "site", "copy", "reply")
    )
    primary = restored and pass_arm[2] and pass_arm[3]
    excess = (loss[:, 2:, 4] - loss[:, 2:, 2]).mean(0)
    transfer = primary and (excess <= 0.001).all()
    wall = (
        np.stack([raw[k][:, :, :, 1].reshape(-1, 2) for k in ("ns", "decodeNs")]) / 1e3
    )
    cost = np.column_stack(
        [
            wall.mean(1),
            np.median(wall[:, :, 0], axis=1),
            np.quantile(wall[:, :, 0], 0.95, axis=1),
        ]
    )
    return {
        "loss": loss,
        "correct": correct,
        "main": main.mean(0),
        "acc": acc.mean(0),
        "gain": diff.mean(0),
        "bounds": bounds,
        "excess": excess,
        "cost": cost,
        "restored": np.asarray(restored),
        "primary": np.asarray(primary),
        "transfer": np.asarray(transfer),
    }


def report():
    return {
        "run": 9466,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9463, 9464, 9465)],
        "seed": 946601,
        "arms": [*m.POLICIES, "oracle"],
        "layout": "History by present condition by arm. Squared probability error and correct out of 32 on stale data. Main weights .75 stable plus .25 reverse. Gains are comparison loss minus half loss. Costs in us, mean wall, mean CPU, median and p95 wall, query and joint five-reader computation.",
    }, evaluate(m.read(9463), m.read(9464))


if __name__ == "__main__":
    m.io.save(m.file(9466, "score"), *report())
