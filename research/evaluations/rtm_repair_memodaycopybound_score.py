"""R9472. Confirm the bounded candidate against the original five readers."""

import numpy as np
import rtm_repair_memodaycopybound_theory as m
import rtm_repair_memodaycopyprior_data as base


def evaluate(bank, raw):
    p = np.concatenate(
        (raw["prob"][:, :, :, 1], raw["candidateProb"][:, :, :, 1, None]), axis=-2
    )
    truth = (bank["old"][:, None, :] != bank["truth"])[:, None, :, None, :]
    loss = np.square(p - truth).mean((-1, 2))
    correct = ((p > 0.5) == truth).sum(-1).mean(2)

    def weighted(arr):
        return 0.75 * arr[:, 0] + 0.25 * arr[:, 1]

    main = weighted(loss)
    acc = weighted(correct).mean(0)
    diff = main - main[:, -1:]
    rng = np.random.default_rng(947201)
    counts = np.stack(
        [
            np.bincount(row, minlength=len(p))
            for row in rng.integers(len(p), size=(4096, len(p)))
        ]
    )
    bounds = np.quantile(counts @ diff / len(p), [0.025, 0.975], axis=0).T
    signed = diff.mean(0)
    passed = (signed >= 0.0001) & (bounds[:, 0] > 0) & (acc <= acc[-1] + 0.1)
    restored = all(
        np.array_equal(raw[k][:, :, :, :2], raw[k][:, :, :, 2:])
        for k in ("site", "copy", "reply", "prob", "candidateProb")
    )
    primary = restored and passed[2] and passed[3]
    excess = (loss[:, 2:, -1] - loss[:, 2:, 2]).mean(0)
    transfer = primary and (excess <= 0.001).all()
    replace = (
        transfer
        and signed[4] >= -0.0001
        and loss[:, 3, 5].mean() < loss[:, 3, 4].mean()
    )
    ns = (
        np.stack(
            [
                raw[k][:, :, :, 1].reshape(-1, 2)
                for k in ("ns", "decodeNs", "candidateNs")
            ]
        )
        / 1e3
    )
    cost = np.column_stack(
        [
            ns.mean(1),
            np.median(ns[:, :, 0], axis=1),
            np.percentile(ns[:, :, 0], 95, axis=1),
        ]
    )
    return {
        "loss": loss,
        "correct": correct,
        "main": main.mean(0),
        "acc": acc,
        "gain": signed,
        "bounds": bounds,
        "excess": excess,
        "cost": cost,
        "restored": np.asarray(restored),
        "primary": np.asarray(primary),
        "transfer": np.asarray(transfer),
        "replace": np.asarray(replace),
    }


def report():
    return {
        "run": 9472,
        "registration": m.REG,
        "sources": [m.PINS[i] for i in range(9468, 9472)],
        "seed": 947201,
        "arms": [*base.POLICIES, "bounded"],
        "layout": "Loss and correct per history, world and reader. Gain = other loss minus bounded loss. Wall mean, CPU mean, median and p95 wall in us for eight probes, five readers and separately the candidate.",
    }, evaluate(m.read(9469), m.read(9470))


if __name__ == "__main__":
    m.io.save(m.file(9472, "score"), *report())
